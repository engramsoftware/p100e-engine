# Security Policy

## Reporting a Vulnerability

If you discover a security issue in `p100e` (such as an HTTP server flaw, SSRF via remote image URLs, API key handling issue, or memory safety bug), please report it privately using GitHub Security Advisories on this repository rather than opening a public issue.

## Deployment Hardening Notes

- By default, `p100e-server` binds to `127.0.0.1`. When exposing the server on a LAN (`--host 0.0.0.0` or `python p100e.py start --share`), always enable `--api-key-file` and `--p100e-no-remote-images` (which `p100e.py start --share` sets automatically).
- Narrow `--cors-origins` when running on a shared network.
- Never deploy `p100e-server-fake` outside local testing.
