# Security

oiu serves a model to anyone who can reach its Unix socket, its optional HTTPS port or its optional plain HTTP port, and requests carry conversation content. A way past its access control, or conversation content that reaches the wrong place, must reach the maintainer privately before it becomes public.

## Listeners and access control

- **Unix socket (default).** Created with mode `0600` in a directory with mode `0700`, so only your macOS user account can connect. Needs no API key.
- **HTTPS listener (`[tls]`, off by default).** Protected by TLS (expired certificates are refused at startup) and a constant-time API key check on every request before reading the body. Binds `loopback` by default; binding all interfaces requires `tls.address = "all"` explicitly.
- **Loopback plain HTTP listener (`http.port`, off by default).** Binds `loopback` (`127.0.0.1` and `::1`) only. Protected by the same constant-time API key check, plus HTTP 403 refusals for any `Origin` header (browser cross-origin requests) and any `Host` header other than `localhost`, `127.0.0.1` or `[::1]` (DNS rebinding).
- **Network plain HTTP listener (`http.insecure_address`, off by default).** Opt-in only; keeps the API key check and `Origin` refusal, but carries keys and conversations without TLS. On `tailscale`, WireGuard encrypts the transport; on a local network, prefer HTTPS instead.

## Supported versions

The latest release gets security fixes. Older versions do not, so update first when a problem is fixed in a newer one.

## Report a vulnerability

Use the "Report a vulnerability" button on the repository's Security tab, which opens a private report. Do not open a public issue for a vulnerability.

A report should contain:

- the output of `oiu --version --json`;
- the Mac model and the macOS version;
- the configuration, with paths and keys you do not want to share removed;
- the log lines around the problem;
- the steps that show the problem, as small as possible.

## What counts as a vulnerability

- Another user on the Mac who can connect to the Unix socket. The socket should have mode `0600` in a directory with mode `0700`.
- A request on an HTTPS or plain HTTP port that is served without the right API key, or a way to learn the key.
- A browser `Origin` request or DNS-rebinding `Host` request that bypasses the plain HTTP guard.
- An unauthenticated request on an HTTPS or plain HTTP port that crashes the daemon or makes it use a lot of memory.
- Prompt or answer text that reaches the log, or that other users on the Mac can read.
- A request that makes the daemon read or write files outside its model directory, its socket directory and its cache directory.

## What does not count

- Anyone with the API key, or with access to your user account, can use the model. That is the access control working as [documented](docs/remote-access.md).
- A program that runs as your user, or an administrator, that reads the encrypted disk cache. `disk_cache_encryption` protects [copies of the files](docs/privacy.md#encryption-of-saved-conversations), not the running Mac.
- The model's answers. oiu passes them on as they are. uio decides what runs, inside its own sandbox.
