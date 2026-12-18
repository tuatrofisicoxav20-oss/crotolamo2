"""Revisión final x10 (diciembre): lo que la revisión de los cabos de la auditoría
encontró en el apagado, después de 3993c47.

- El Ctrl-C que corta la ESPERA de un cierre MCP (no el cierre): close_all(), en
  atexit, espera a sus hilos de cierre; el corte cae en `hilo.join()`, el intérprete
  para esos hilos daemon a medio close() (en la gracia del EOF, antes de su SIGTERM)
  y el server sobrevivía a Crotolamo. No hacía falta un segundo Ctrl-C a propósito:
  basta la autorrepetición de la tecla mantenida. Lo mismo con un Ctrl-C en el
  arranque y otra señal detrás, y con el cierre en serie de respaldo.
- La señal repetida reiniciaba el apagado por señal del listener, anidada dentro
  del primero: con la tecla mantenida la pila se agotaba y el remate (SIGKILL) de
  los servers que ignoran el SIGTERM se perdía.

Deterministas: en los tests de proceso el corte no se manda, se lanza justo donde
caería, con el hilo de cierre ya aparcado en su gracia. El hilo no sale de ahí
hasta el final del test: si el server muere es porque alguien lo remató, no porque
close() siguió su curso. Y "al salir" corre lo que el bridge apuntó en atexit, en
el orden de atexit (al revés), no una función elegida a mano.
"""

from __future__ import annotations

import collections
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable

import pytest

from crotolamo.core import router
from crotolamo.mcp import bridge
from crotolamo.mcp.client import StdioMCPClient
from crotolamo.settings import Settings
from crotolamo.tools.base import Registry
from interfaces import listener
from tests.test_auditoria_voice_listener import _parchear_salida, _Salida
from tests.test_integracion_final3 import _SHELL
from tests.test_revision_final_x9vida2 import FAKE, RAIZ, _esperar, _recoger, _terco, _vivo

# No contesta nada (el handshake no acaba), no lee stdin (sordo al EOF) e ignora el
# SIGTERM. Deja su pid en un archivo.
_MUDO = """\
import os, signal, sys, time
signal.signal(signal.SIGTERM, signal.SIG_IGN)
with open(sys.argv[1] + ".tmp", "w") as f:
    f.write(str(os.getpid()))
os.replace(sys.argv[1] + ".tmp", sys.argv[1])
time.sleep(600)
"""


def _settings(servers: dict[str, Any], startup_timeout_s: float = 10) -> Settings:
    raw = {"enabled": True, "timeout_s": 5, "startup_timeout_s": startup_timeout_s,
           "servers": servers}
    return Settings(raw={"mcp": raw}, user="t", home=Path("/tmp"))


def _tercos(tmp_path: Path, nombres: tuple[str, ...]) -> tuple[dict[str, Any], list[Path]]:
    """Un server terco (wrapper `sh -c`, nieto que ignora el EOF y el SIGTERM) por
    nombre, cada uno con su archivo de pid."""
    servers: dict[str, Any] = {}
    pidfiles: list[Path] = []
    for nombre in nombres:
        carpeta = tmp_path / nombre
        carpeta.mkdir()
        comando, env, pidfile = _terco(carpeta)
        servers[nombre] = {"command": comando, "env": env}
        pidfiles.append(pidfile)
    return servers, pidfiles


@pytest.fixture
def atexit_del_bridge(monkeypatch):
    """Lo que el bridge apunta en atexit durante el test, sin apuntarlo de verdad.
    Da (apuntados, salir): la lista, en el orden en que se apuntaron, y la función
    que los corre como el intérprete al salir: al revés y cada llamada aislada (lo
    que lance una no impide la siguiente)."""
    apuntados: list[Callable[..., object]] = []
    real = bridge.atexit.register

    def register(func, *args, **kwargs):
        if getattr(func, "__module__", "") == bridge.__name__:
            apuntados.append(func)
            return func
        return real(func, *args, **kwargs)

    monkeypatch.setattr(bridge, "_ATEXIT_REGISTERED", False)
    monkeypatch.setattr(bridge.atexit, "register", register)

    def salir() -> None:
        for func in reversed(apuntados):
            try:
                func()
            except BaseException:  # noqa: BLE001 - como atexit: se avisa y se sigue
                pass

    return apuntados, salir


class _CierresAparcados:
    """Aparca cada close() (solo en los hilos `mcp-*-cierre`) en su primera espera, la
    gracia del EOF, y lanza `corte` en el `hilo.join()` de quien los espera cuando
    los `n` están aparcados. `soltar()` los deja seguir."""

    def __init__(self, monkeypatch, n: int, corte: type[BaseException]) -> None:
        self.aparcados = threading.Semaphore(0)
        self.sigue = threading.Event()
        self.cortes = [corte]
        espera_real = StdioMCPClient._wait_exit
        join_real = threading.Thread.join
        yo = self

        def espera(cliente, proc, timeout):
            if threading.current_thread().name.endswith("-cierre") and not yo.sigue.is_set():
                yo.aparcados.release()
                yo.sigue.wait(30)
            return espera_real(cliente, proc, timeout)

        def join(hilo, timeout=None):
            if hilo.name.endswith("-cierre") and yo.cortes:
                for _ in range(n):
                    assert yo.aparcados.acquire(timeout=10), "el cierre no llegó a su gracia"
                raise yo.cortes.pop()()
            return join_real(hilo, timeout)

        monkeypatch.setattr(StdioMCPClient, "_wait_exit", espera)
        monkeypatch.setattr(threading.Thread, "join", join)
        self._join_real = join_real

    def soltar(self) -> None:
        self.sigue.set()
        for hilo in threading.enumerate():
            if hilo.name.endswith("-cierre"):
                self._join_real(hilo, 15)


def _limpiar(pids: list[int], clientes: list[StdioMCPClient]) -> None:
    for pid in pids:
        if _vivo(pid):
            os.kill(pid, signal.SIGKILL)
    for cliente in clientes:
        if cliente._proc is not None:
            _recoger(cliente)
    bridge.close_all()
    for name in router.dynamic_groups():
        router.unregister_group(name)


# ---------------------------------------------------------------------------
# El corte en la espera de un cierre: el server no queda vivo
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("corte", [KeyboardInterrupt, SystemExit])
def test_un_ctrl_c_en_la_espera_de_close_all_no_deja_vivo_al_server(
        tmp_path, monkeypatch, atexit_del_bridge, corte):
    """"salir" (o Ctrl-C en el prompt), close_all() en atexit, y otro Ctrl-C mientras
    espera a su hilo de cierre. Los hilos son daemon: el intérprete los para a medio
    close(), antes de su SIGTERM."""
    _, salir = atexit_del_bridge
    bridge.close_all()
    servers, pidfiles = _tercos(tmp_path, ("terco",))
    bridge.register_mcp_tools(Registry(), _settings(servers))
    cliente = bridge._STATE["terco"].client
    pid = int(pidfiles[0].read_text())
    cierres = _CierresAparcados(monkeypatch, 1, corte)
    try:
        salir()                                    # lo que corre al salir el proceso
        assert not cierres.cortes, "el corte no llegó a lanzarse en hilo.join()"
        assert _esperar(lambda: not _vivo(pid), 3.0), "el server quedó huérfano"
    finally:
        cierres.soltar()
        _limpiar([pid], [cliente])


def test_dos_ctrl_c_en_el_arranque_no_dejan_vivos_a_los_servers(
        tmp_path, monkeypatch, atexit_del_bridge):
    """Arranque con dos servers que no contestan: Ctrl-C (register_mcp_tools cierra lo
    lanzado, a la vez y esperando) y otro Ctrl-C en esa espera. El proceso sale y
    close_all(), en atexit, ya no ve a nadie: el hilo del handshake, al que el
    close() despertó, sacó al cliente de _STARTING con su cierre aún en marcha.
    Con UN server el cierre va por el hilo principal y ya lo cubría close()."""
    _, salir = atexit_del_bridge
    bridge.close_all()
    guion = tmp_path / "mudo.py"
    guion.write_text(_MUDO, encoding="utf-8")
    pidfiles = [tmp_path / f"mudo{i}.pid" for i in range(2)]
    servers = {f"mudo{i}": {"command": [sys.executable, str(guion), str(pidfiles[i])]}
               for i in range(2)}
    lanzados: list[StdioMCPClient] = []
    start_real = StdioMCPClient.start

    def start(cliente):
        lanzados.append(cliente)
        return start_real(cliente)

    monkeypatch.setattr(StdioMCPClient, "start", start)

    primer_corte = [KeyboardInterrupt]
    result_real = bridge.Future.result

    def result(futuro, timeout=None):
        if primer_corte:                           # el hilo principal espera el 1er handshake
            assert _esperar(lambda: all(p.exists() for p in pidfiles), 10)
            raise primer_corte.pop()()
        return result_real(futuro, timeout)

    monkeypatch.setattr(bridge.Future, "result", result)
    cierres = _CierresAparcados(monkeypatch, 2, KeyboardInterrupt)
    pids: list[int] = []
    try:
        with pytest.raises(KeyboardInterrupt):
            bridge.register_mcp_tools(Registry(), _settings(servers, startup_timeout_s=30))
        assert not primer_corte and not cierres.cortes, "no se dieron los dos cortes"
        pids = [int(p.read_text()) for p in pidfiles]
        salir()                                    # el shell no atrapa el Ctrl-C: sale
        assert _esperar(lambda: not any(_vivo(p) for p in pids), 3.0), "servers huérfanos"
    finally:
        cierres.soltar()
        _limpiar(pids or [int(p.read_text()) for p in pidfiles if p.exists()], lanzados)


def test_un_ctrl_c_en_el_cierre_en_serie_no_deja_vivo_al_siguiente(
        tmp_path, monkeypatch, atexit_del_bridge):
    """Sin hilos libres close_all() cierra en serie, en el hilo principal. El Ctrl-C
    mata al que se estaba cerrando (el except de close()) y corta el bucle ahí: el
    siguiente seguía conectado, y vivo al salir."""
    _, salir = atexit_del_bridge
    bridge.close_all()
    servers, pidfiles = _tercos(tmp_path, ("a", "b"))
    bridge.register_mcp_tools(Registry(), _settings(servers))
    clientes = [bridge._STATE[n].client for n in ("a", "b")]
    pids = [int(p.read_text()) for p in pidfiles]
    start_real = threading.Thread.start

    def start(hilo: threading.Thread) -> None:
        if hilo.name.endswith("-cierre"):
            raise RuntimeError("can't start new thread")
        return start_real(hilo)

    cortes = [KeyboardInterrupt]
    espera_real = StdioMCPClient._wait_exit

    def espera(cliente, proc, timeout):
        if cortes:                                 # la gracia del EOF del primero
            raise cortes.pop()()
        return espera_real(cliente, proc, timeout)

    monkeypatch.setattr(threading.Thread, "start", start)
    monkeypatch.setattr(StdioMCPClient, "_wait_exit", espera)
    try:
        salir()
        assert not cortes, "el corte no llegó a lanzarse dentro del primer close()"
        assert _esperar(lambda: not any(_vivo(p) for p in pids), 3.0), "server huérfano"
    finally:
        _limpiar(pids, clientes)


# ---------------------------------------------------------------------------
# El remate en sí (bridge.kill_leftovers)
# ---------------------------------------------------------------------------
def test_el_remate_aguanta_otro_ctrl_c_a_media_pasada(tmp_path, monkeypatch):
    """Una tecla mantenida son ~30 SIGINT por segundo: el que cae a media pasada del
    remate (dentro de su `try`) no lo deja a medias (se repite) ni sale de él (es una
    llamada de atexit). El que llega al entrar o mientras se atiende el anterior sí
    sale: es el límite de las ráfagas, y por eso el remate va dos veces."""
    bridge.close_all()
    servers, pidfiles = _tercos(tmp_path, ("a", "b"))
    bridge.register_mcp_tools(Registry(), _settings(servers))
    clientes = [bridge._STATE[n].client for n in ("a", "b")]
    pids = [int(p.read_text()) for p in pidfiles]
    cortes = [KeyboardInterrupt, KeyboardInterrupt, KeyboardInterrupt]
    real = StdioMCPClient.kill_if_survives

    def kill_if_survives(cliente, deadline):
        if cortes:
            raise cortes.pop()()
        return real(cliente, deadline)

    monkeypatch.setattr(StdioMCPClient, "kill_if_survives", kill_if_survives)
    try:
        bridge.kill_leftovers()                    # no lanza
        assert not cortes
        assert _esperar(lambda: not any(_vivo(p) for p in pids), 3.0), "server huérfano"
    finally:
        _limpiar(pids, clientes)


def test_el_fallo_de_un_cliente_no_deja_sin_rematar_al_siguiente(tmp_path, monkeypatch):
    """Best-effort por cliente: si rematar a uno lanza (una excepción cualquiera, no un
    corte), el siguiente se remata igual. Sin eso la pasada se repetía 50 veces
    tropezando en el mismo y el de detrás quedaba vivo."""
    bridge.close_all()
    servers, pidfiles = _tercos(tmp_path, ("a", "b"))
    bridge.register_mcp_tools(Registry(), _settings(servers))
    clientes = [bridge._STATE[n].client for n in ("a", "b")]
    pids = [int(p.read_text()) for p in pidfiles]
    real = StdioMCPClient.kill_if_survives

    def kill_if_survives(cliente, deadline):
        if cliente is clientes[0]:
            raise OSError("no pude rematarlo")
        return real(cliente, deadline)

    monkeypatch.setattr(bridge, "_LANZADOS", list(clientes))   # el orden de la pasada, fijado
    monkeypatch.setattr(StdioMCPClient, "kill_if_survives", kill_if_survives)
    try:
        bridge.kill_leftovers()                    # no lanza
        assert _esperar(lambda: not _vivo(pids[1]), 3.0), "el siguiente quedó sin rematar"
    finally:
        _limpiar(pids, clientes)


def test_el_remate_no_espera_a_nadie(tmp_path, monkeypatch):
    """SIGKILL sin esperar: quien corta se va. El plazo que el remate le pasa a cada
    cliente ya está vencido al llamarlo. Si le diera gracia, el Ctrl-C dejaría de
    acortar la salida y, con la tecla mantenida, otro corte caería en esa espera con
    el server aún vivo. Sin reloj de pared: se mira el plazo, no lo que tarda."""
    bridge.close_all()
    servers, pidfiles = _tercos(tmp_path, ("a", "b"))
    bridge.register_mcp_tools(Registry(), _settings(servers))
    clientes = [bridge._STATE[n].client for n in ("a", "b")]
    pids = [int(p.read_text()) for p in pidfiles]
    margenes: dict[str, float] = {}
    real = StdioMCPClient.kill_if_survives

    def kill_if_survives(cliente, deadline):
        margenes[cliente.name] = deadline - time.monotonic()
        return real(cliente, deadline)

    monkeypatch.setattr(StdioMCPClient, "kill_if_survives", kill_if_survives)
    try:
        bridge.kill_leftovers()
        assert {"a", "b"} <= set(margenes), margenes
        assert max(margenes.values()) <= 0, f"el remate da plazo: {margenes}"
        assert _esperar(lambda: not any(_vivo(p) for p in pids), 3.0), "server huérfano"
    finally:
        _limpiar(pids, clientes)


def test_el_cierre_de_atexit_remata_en_el_mismo_corte(tmp_path, monkeypatch):
    """El remate no espera a la siguiente llamada de atexit: va también en el finally
    del cierre. Entre el corte y esa otra llamada el intérprete escribe la traza del
    corte, y otro Ctrl-C en ese rato la cortaba al entrar, antes de su primer try
    (ráfagas de 1000 a 8000 SIGINT por segundo: 7 de 45 salidas con el server vivo)."""
    bridge.close_all()
    servers, pidfiles = _tercos(tmp_path, ("terco",))
    bridge.register_mcp_tools(Registry(), _settings(servers))
    cliente = bridge._STATE["terco"].client
    pid = int(pidfiles[0].read_text())

    def cortado() -> None:
        raise KeyboardInterrupt

    try:
        with monkeypatch.context() as parche:
            parche.setattr(bridge, "close_all", cortado)
            with pytest.raises(KeyboardInterrupt):
                bridge._cerrar_al_salir()
        assert _esperar(lambda: not _vivo(pid), 3.0), "el server quedó huérfano"
    finally:
        _limpiar([pid], [cliente])


def test_el_remate_tiene_ademas_su_propia_llamada_de_atexit(tmp_path, atexit_del_bridge):
    """Ninguna de las dos es segura sola: un Ctrl-C pendiente justo al entrar corta
    una función antes de su primer try. Si corta la del cierre (aquí, a mano), el
    remate de su finally no llega a correr: lo hace la otra llamada de atexit."""
    apuntados, salir = atexit_del_bridge
    bridge.close_all()
    servers, pidfiles = _tercos(tmp_path, ("terco",))
    bridge.register_mcp_tools(Registry(), _settings(servers))
    cliente = bridge._STATE["terco"].client
    pid = int(pidfiles[0].read_text())

    def cortado() -> None:
        raise KeyboardInterrupt

    try:
        apuntados[apuntados.index(bridge._cerrar_al_salir)] = cortado
        salir()
        assert _esperar(lambda: not _vivo(pid), 3.0), "el server quedó huérfano"
    finally:
        _limpiar([pid], [cliente])


def test_el_remate_corre_tras_el_cierre_y_no_le_quita_su_gracia_a_nadie(atexit_del_bridge):
    """Sin corte, la salida sigue siendo la educada: close_all() primero (EOF y su
    gracia) y el remate después, que ya no encuentra a nadie. Un server que tarda en
    limpiar tras el EOF termina SOLO (rc 0), no por el SIGKILL del remate."""
    apuntados, salir = atexit_del_bridge
    bridge.close_all()
    lento = {"command": [sys.executable, str(FAKE)], "env": {"FAKE_MCP_EOF_DELAY": "0.3"}}
    bridge.register_mcp_tools(Registry(), _settings({"lento": lento}))
    proc = bridge._STATE["lento"].client._proc
    assert proc is not None
    try:
        # atexit corre al revés: el remate se apunta ANTES para correr DESPUÉS.
        assert apuntados == [bridge.kill_leftovers, bridge._cerrar_al_salir]
        salir()
        assert proc.returncode == 0, "el server no terminó su limpieza: lo mataron"
        assert bridge.connected_servers() == []
    finally:
        _limpiar([], [])


# Un server que, antes de atender, abre un proceso SUELTO (su propia sesión) sin
# redirigirle la salida: el suelto hereda stdout y stderr, que son las tuberías
# del cliente. Es lo que hace la tool de un server que "abre una app".
_CON_UN_SUELTO = """\
import os, runpy, subprocess, sys
suelto = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"],
                          start_new_session=True)
with open(sys.argv[1] + ".tmp", "w") as f:
    f.write(str(suelto.pid))
os.replace(sys.argv[1] + ".tmp", sys.argv[1])
fake = sys.argv[2]
sys.argv = [fake]
runpy.run_path(fake, run_name="__main__")
"""


def test_el_remate_no_senala_al_grupo_de_un_cierre_que_ya_termino(tmp_path, monkeypatch):
    """Un server retirado a media sesión con un descendiente suelto que retiene las
    tuberías: su close() terminó (EOF, SIGTERM, SIGKILL), su pid está recogido, pero
    su hilo lector sigue vivo y el cliente sigue en _LANZADOS. El remate de la salida
    no puede mandar SIGKILL a ese número de grupo: ya no es del server, y si el
    kernel se lo dio a otro proceso (líder de su grupo), mataba a un ajeno."""
    bridge.close_all()
    guion = tmp_path / "con_suelto.py"
    guion.write_text(_CON_UN_SUELTO, encoding="utf-8")
    pidfile = tmp_path / "suelto.pid"
    registry = Registry()
    bridge.register_mcp_tools(registry, _settings(
        {"fuga": {"command": [sys.executable, str(guion), str(pidfile), str(FAKE)]}}))
    cliente = bridge._STATE["fuga"].client
    assert cliente._proc is not None
    pid = cliente._proc.pid
    suelto = int(pidfile.read_text())
    senales: list[tuple[int, int]] = []
    try:
        assert bridge.unregister_server(registry, "fuga")      # ~5 s: nadie suelta las tuberías
        assert cliente._proc.returncode is not None and cliente._pipe_threads(), \
            "el escenario no se dio: el suelto no retiene las tuberías"
        assert cliente in bridge._LANZADOS
        with monkeypatch.context() as parche:
            parche.setattr(os, "killpg", lambda pgid, sig: senales.append((pgid, sig)))
            bridge.kill_leftovers()
        assert (pid, signal.SIGKILL) not in senales, "SIGKILL a un grupo que ya no es del server"
    finally:
        if _vivo(suelto):
            os.kill(suelto, signal.SIGKILL)
        _limpiar([], [])


# ---------------------------------------------------------------------------
# De punta a punta: el shell de verdad y el Ctrl-C de verdad (SIGINT al proceso)
# ---------------------------------------------------------------------------
# Sin esperas a ojo: el server avisa (un archivo) cuando ve el EOF de su stdin, que
# es cuando close() ya está en su gracia y el hilo principal espera en hilo.join().
_TERCO_QUE_AVISA = """\
import os, runpy, signal, sys, time
signal.signal(signal.SIGTERM, signal.SIG_IGN)
base, fake = sys.argv[1], sys.argv[2]


def marca(nombre):
    with open(f"{base}.{nombre}.tmp", "w") as f:
        f.write(str(os.getpid()))
    os.replace(f"{base}.{nombre}.tmp", f"{base}.{nombre}")


dormir = time.sleep


def sleep(segundos):
    if segundos >= 100:  # el FAKE_MCP_EOF_DELAY: el server ya vio el EOF de stdin
        marca("eof")
    dormir(segundos)


time.sleep = sleep
marca("pid")
sys.argv = [fake]
runpy.run_path(fake, run_name="__main__")
"""

_SHELL_QUE_SALE_CON_MCP = _SHELL + r'''
import json
settings_mod._SETTINGS = Settings(raw={"llm": {"backend": "ollama"}, "mcp": json.loads(sys.argv[2])},
                                  user="test", home=marca.parent)
builtins.input = lambda prompt="": "salir"
# Con la suite lanzada en segundo plano (`pytest &`, nohup) este proceso hereda SIGINT
# en SIG_IGN y CPython no instala su manejador: el Ctrl-C del test se ignoraba, close()
# seguía su curso (3 s, SIGKILL incluido) y el test pasaba sin haber cortado nada.
signal.signal(signal.SIGINT, signal.default_int_handler)
from crotolamo.__main__ import main
raise SystemExit(main(["shell"]))
'''


def test_ctrl_c_durante_el_cierre_mcp_de_la_salida_del_shell(tmp_path):
    """`python -m crotolamo shell`, "salir", y un Ctrl-C mientras atexit cierra un
    server que no sale con el EOF ni con el SIGTERM: el shell sale (rc 0) y el
    server NO queda vivo."""
    guion = tmp_path / "terco_que_avisa.py"
    guion.write_text(_TERCO_QUE_AVISA, encoding="utf-8")
    base = tmp_path / "terco"
    mcp = {"enabled": True, "timeout_s": 5, "startup_timeout_s": 10,
           "servers": {"terco": {"command": [sys.executable, str(guion), str(base), str(FAKE)],
                                 "env": {"FAKE_MCP_EOF_DELAY": "600"}}}}
    env = {k: v for k, v in os.environ.items() if k != "CROTOLAMO_LLM_BACKEND"}
    env.update(HOME=str(tmp_path), PYTHONPATH=str(RAIZ))
    hijo = subprocess.Popen(
        [sys.executable, "-c", _SHELL_QUE_SALE_CON_MCP, str(tmp_path / "extraido"),
         json.dumps(mcp)],
        cwd=RAIZ, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    pid = None
    errores = ""
    try:
        assert _esperar(lambda: Path(f"{base}.eof").exists(), 30), "el cierre MCP no empezó"
        pid = int(Path(f"{base}.pid").read_text())
        hijo.send_signal(signal.SIGINT)            # otro Ctrl-C, en plena gracia del EOF
        _, errores = hijo.communicate(timeout=20)
        # El corte llegó de verdad (atexit lo avisa en stderr). Sin esto, un Ctrl-C que
        # no corta nada deja que close() mate al server por su cuenta: verde en vacío.
        assert "KeyboardInterrupt" in errores, f"el Ctrl-C no cortó la salida\n{errores}"
        assert _esperar(lambda: not _vivo(pid), 3.0), f"el server sobrevivió al shell\n{errores}"
    finally:
        if hijo.poll() is None:
            hijo.kill()
            hijo.communicate()
        # También si el test falló antes de leer el pid: muerto el shell, el server ve
        # el EOF y se queda sus 600 s (FAKE_MCP_EOF_DELAY), sordo al SIGTERM.
        if pid is None and Path(f"{base}.pid").exists():
            pid = int(Path(f"{base}.pid").read_text())
        if pid is not None and _vivo(pid):
            os.killpg(pid, signal.SIGKILL)
    assert hijo.returncode == 0, errores


# ---------------------------------------------------------------------------
# El listener: la señal repetida no reinicia el apagado
# ---------------------------------------------------------------------------
def test_la_senal_repetida_no_reinicia_el_apagado_del_listener(tmp_path, monkeypatch):
    """Cada señal que llega con _graceful_exit en marcha corre el manejador OTRA VEZ,
    anidado justo donde el primero esperaba. Antes cada una repetía el apagado entero
    (otro SIGTERM a los servers MCP, otro vaciado, otra espera) y gastaba pila: con
    ~140 anidadas kill_if_survives lanzaba RecursionError, el best-effort se lo
    tragaba y os._exit salía sin rematar a los servers que ignoran el SIGTERM.
    Sin señales ni azar: el doble del remate llama al manejador como el intérprete."""
    _parchear_salida(monkeypatch, tmp_path / "hud_state.json")
    pasos: collections.Counter[str] = collections.Counter()
    monkeypatch.setattr(listener, "_terminate_media_follower_best_effort", lambda: None)
    monkeypatch.setattr(listener, "_terminate_mcp_best_effort", lambda: pasos.update(["sigterm"]))
    monkeypatch.setattr(listener, "_flush_memoria_best_effort", lambda *a, **k: None)

    def rematar(deadline=None):
        pasos.update(["remate"])
        if pasos["remate"] == 1:
            for _ in range(3):  # tres señales más mientras espera a los servers
                listener._graceful_exit(signal.SIGINT, None)

    monkeypatch.setattr(listener, "_kill_mcp_survivors_best_effort", rematar)
    with pytest.raises(_Salida):
        listener._graceful_exit(signal.SIGINT, None)
    assert pasos == {"sigterm": 1, "remate": 1}


def test_tras_un_apagado_que_no_salio_el_manejador_vuelve_a_valer(tmp_path, monkeypatch):
    """Guarda del arreglo: la marca de "ya apagando" no se queda puesta si os._exit
    no llegó a salir (aquí lo sustituye el test): la señal siguiente apaga otra vez."""
    _parchear_salida(monkeypatch, tmp_path / "hud_state.json")
    veces: list[int] = []
    monkeypatch.setattr(listener, "_terminate_media_follower_best_effort", lambda: None)
    monkeypatch.setattr(listener, "_terminate_mcp_best_effort", lambda: veces.append(1))
    monkeypatch.setattr(listener, "_flush_memoria_best_effort", lambda *a, **k: None)
    monkeypatch.setattr(listener, "_kill_mcp_survivors_best_effort", lambda deadline=None: None)
    for _ in range(2):
        with pytest.raises(_Salida):
            listener._graceful_exit(signal.SIGTERM, None)
    assert len(veces) == 2


def test_el_aviso_del_apagado_no_espera_a_una_salida_atascada(tmp_path, monkeypatch):
    """Con la terminal parada (Ctrl-S) o la tubería de stdout llena, el print del
    aviso se quedaba en write() sin plazo, y es lo primero del apagado: ni SIGTERM a
    los servers MCP ni idle. Mientras la señal repetida reiniciaba el apagado, la
    siguiente lo desatascaba (su print anidado lanzaba "reentrant call" y ese nivel
    seguía); con el apagado de una sola vez solo quedaba el SIGKILL. Sin señales: una
    tubería llena de verdad hace de stdout, y el manejador corre en un hilo para que
    el test tenga plazo (si se atasca, se le suelta la tubería y el test falla)."""
    _parchear_salida(monkeypatch, tmp_path / "hud_state.json")
    pasos: list[str] = []
    vencido = threading.Event()

    def sigterm() -> None:
        if vencido.is_set():  # el test ya acabó: este hilo no debe llegar al os._exit real
            raise _Salida(99)
        pasos.append("sigterm")

    monkeypatch.setattr(listener, "_terminate_media_follower_best_effort", lambda: None)
    monkeypatch.setattr(listener, "_terminate_mcp_best_effort", sigterm)
    monkeypatch.setattr(listener, "_flush_memoria_best_effort", lambda *a, **k: None)
    monkeypatch.setattr(listener, "_kill_mcp_survivors_best_effort", lambda deadline=None: None)
    lectura, escritura = os.pipe()
    os.set_blocking(escritura, False)
    for trozo in (b"x" * 4096, b"x"):
        try:
            while True:
                os.write(escritura, trozo)
        except BlockingIOError:
            pass
    os.set_blocking(escritura, True)
    salida = os.fdopen(escritura, "w", encoding="utf-8")  # como sys.stdout a una tubería
    monkeypatch.setattr(sys, "stdout", salida)
    fin: list[str] = []

    def apagar() -> None:
        try:
            listener._graceful_exit(signal.SIGTERM, None)
        except _Salida:
            fin.append("salió")

    hilo = threading.Thread(target=apagar, daemon=True)
    hilo.start()
    hilo.join(5)
    atascado = hilo.is_alive()
    try:
        # Soltar la tubería pase lo que pase: un aviso atascado en write() sale ahora.
        os.set_blocking(lectura, False)
        plazo = time.monotonic() + 10
        while hilo.is_alive() and time.monotonic() < plazo:
            try:
                os.read(lectura, 65536)
            except BlockingIOError:
                time.sleep(0.01)
        hilo.join(5)
    finally:
        vencido.set()
        os.close(lectura)
        try:
            salida.close()
        except OSError:
            pass
    assert not atascado, "el aviso del apagado se quedó esperando a la salida"
    assert fin == ["salió"]
    assert pasos == ["sigterm"]
