"""Проверка пароля для режима администратора в локальном сеансе."""

import getpass
import hashlib
import hmac
import os
import sys
import warnings


_ITERATIONS = 600_000
_SALT = bytes.fromhex("abc34acbca3b4025c990ea1819189741eb858a8107a522d39d93f13857ae8025")
_PASSWORD_HASH = bytes.fromhex("9e229f3f273e0e0ab1c53699c010fa2f71404738d77f64fe5f0c7c8ca0f8d290")


def verify_admin_password(password: str) -> bool:
    try:
        encoded = password.encode("utf-8")
    except UnicodeEncodeError:
        return False
    candidate = hashlib.pbkdf2_hmac("sha256", encoded, _SALT, _ITERATIONS)
    return hmac.compare_digest(candidate, _PASSWORD_HASH)


def _read_windows_password(prompt: str) -> str:
    import ctypes
    import msvcrt
    from ctypes import wintypes

    console = ctypes.WinDLL("kernel32", use_last_error=True)
    handle = wintypes.HANDLE(msvcrt.get_osfhandle(sys.stdin.fileno()))
    mode = wintypes.DWORD()
    enable_echo_input = 0x0004
    if not console.GetConsoleMode(handle, ctypes.byref(mode)):
        raise ctypes.WinError(ctypes.get_last_error())
    if not console.SetConsoleMode(handle, wintypes.DWORD(mode.value & ~enable_echo_input)):
        raise ctypes.WinError(ctypes.get_last_error())

    try:
        # Построчное чтение сохраняет символы, которые getwch теряет в Windows Terminal.
        print(prompt, end="", file=sys.stderr, flush=True)
        password = sys.stdin.readline()
        if not password:
            raise EOFError
        return password.rstrip("\r\n")
    finally:
        if not console.SetConsoleMode(handle, mode):
            raise ctypes.WinError(ctypes.get_last_error())
        print(file=sys.stderr, flush=True)


def _read_password() -> str:
    prompt = "Пароль администратора: "
    if os.name == "nt":
        return _read_windows_password(prompt)
    with warnings.catch_warnings():
        warnings.simplefilter("error", getpass.GetPassWarning)
        return getpass.getpass(prompt)


class AdminSession:
    def __init__(self) -> None:
        self._admin_mode = False

    @property
    def admin_mode(self) -> bool:
        return self._admin_mode

    def require_admin(self) -> None:
        if not self.admin_mode:
            raise PermissionError("Требуется активный режим администратора. Используйте /admin.")

    def handle_command(self, command: str) -> str | None:
        """Обрабатывает /admin и запрашивает пароль через скрытый ввод."""
        parts = command.split(maxsplit=1)
        if not parts or parts[0] != "/admin":
            return None
        if len(parts) != 1:
            return "Введите /admin отдельно, затем ответьте на скрытый запрос пароля."
        if self._admin_mode:
            self._admin_mode = False
            return "Режим администратора выключен."

        try:
            password = _read_password()
        except (EOFError, KeyboardInterrupt, OSError, getpass.GetPassWarning):
            return "Ввод пароля отменён или недоступен."

        if verify_admin_password(password):
            self._admin_mode = True
            return "Режим администратора включён."
        return "Неверный пароль."


ADMIN_SESSION = AdminSession()
