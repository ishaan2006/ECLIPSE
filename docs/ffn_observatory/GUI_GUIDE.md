# FFN Observatory GUI guide

Run `./observatory.sh` from the repository root. The launcher creates `.venv` when needed, installs the pinned
project and observatory requirements, chooses an available loopback port, and opens the local interface. Use
`./observatory.sh --yes --no-browser` for an unattended start; it prints an `OBSERVATORY_URL=...` line.

The Setup page reports Python, installed dependencies, available compute device, browser tooling, disk space,
shared asset links, and build directory access. Each failed check includes a concrete fix. The Guide page provides
the basic run workflow. The application is local-only; do not expose it on a network interface.

For troubleshooting, review [TROUBLESHOOTING.md](TROUBLESHOOTING.md). Run outputs are stored under `build/`.
