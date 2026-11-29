"""ZMQ endpoints of the data-parallel server (server/dp_launch.py), all ipc sockets in one directory per launch:
  engine<e>  PULL bound by engine core e: requests from every API server (PUSH, full mesh);
  api<a>     PULL bound by API server a: token events from every engine core (PUSH, full mesh);
  loads      PULL bound by the coordinator: (engine, load) reports of the engine cores (PUSH);
  published  PUB bound by the coordinator: the list of every engine core's load, to the API servers (SUB).
Messages are Python objects (send_pyobj / recv_pyobj)."""
import zmq


def socket(kind, directory, name, bind=False):
    """A ZMQ socket of kind bound or connected to the ipc endpoint name of directory."""
    s = zmq.Context.instance().socket(kind)
    if bind:
        s.bind(f"ipc://{directory}/{name}")
    else:
        s.connect(f"ipc://{directory}/{name}")
    return s
