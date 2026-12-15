"""Allow only the explicit loopback HTTP test to open a socket."""

import socket
from unittest.mock import patch


def local_only(method):
    def guarded(sock, address, *args, **kwargs):
        if not isinstance(address, tuple) or address[0] != "127.0.0.1":
            raise AssertionError("external sockets are forbidden during offline tests")
        return method(sock, address, *args, **kwargs)
    return guarded


for name in ("connect", "connect_ex", "bind"):
    patch.object(socket.socket, name, local_only(getattr(socket.socket, name))).start()
patch.object(socket.socket, "sendto", side_effect=AssertionError("UDP disabled")).start()
