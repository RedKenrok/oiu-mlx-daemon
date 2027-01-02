# Network and remote access

uio on another Mac or a program on this Mac that cannot use a Unix socket can reach oiu over HTTPS or, when needed, over plain HTTP on loopback. A new installation listens only on the Unix socket (`~/run/oiu.sock`, mode `0600`). Every network listener is off by default and requires an API key.

## Quick setup with `oiu remote`

Use `oiu remote enable` to create an API key (mode `0600`), generate or fetch a certificate, write `[tls]` to `~/.config/oiu/config.toml`, and reinstall the LaunchAgent when one is installed:

```sh
# 1. Local programs on this Mac (binds loopback: 127.0.0.1 and ::1, self-signed localhost cert)
oiu remote enable --local

# 2. Other devices on your Tailscale network (binds tailscale IPs, fetches a trusted cert with tailscale cert)
oiu remote enable --tailscale

# 3. Other devices on your local network (binds all: 0.0.0.0 and ::, self-signed .local + IP cert)
oiu remote enable --lan --bonjour
```

Add `--port PORT` to change the port from the default `8443`. Each command prints the base URL, the API key file path, the certificate's SHA-256 fingerprint (for pinning self-signed certificates), and a ready `uio settings set` line. It never prints the key itself.

- **Local Network permission prompt (`--lan`).** The first connection from another device on the local network can trigger the macOS "Local Network" permission prompt. Allow `oiu` there so LAN devices can connect. With `--bonjour` (`tls.bonjour = true`), launchd advertises the HTTPS socket as `_oiu._tcp` under the Mac's `.local` name.
- **Inspect or turn off.** Run `oiu remote status` to see active listeners, certificate names, expiry date, days left, SHA-256 fingerprint, and key file path (never the key). Run `oiu remote disable` to remove `[tls]` and `[http]` settings and reinstall the LaunchAgent so only the Unix socket stays open.
- **Renew certificates.** Tailscale certificates last 90 days and self-signed certificates last 365 days. Run `oiu remote renew` to refresh the certificate file in place. The daemon reads the certificate on every start, so a renewed file takes effect after `oiu unload` or the next idle exit without reinstalling. At startup, the daemon logs a warning when fewer than 14 days remain and refuses to start the HTTPS listener if the certificate has expired. `oiu doctor` also reports the days remaining.

## Manual `[tls]` configuration

Put the `[tls]` table after the top-level settings in `~/.config/oiu/config.toml`:

```toml
model = "mlx-community/Qwen3.5-4B-OptiQ-4bit"

[tls]
address = "tailscale"
port = 8443
certificate = "~/.config/oiu/tls/tailscale-cert.pem"
key = "~/.config/oiu/tls/tailscale-key.pem"
api_key_file = "~/.config/oiu/api-key"
bonjour = false
```

`tls.address` accepts:

- `"loopback"` (default): `127.0.0.1` and `::1`, for programs on the same Mac.
- `"lan"`: binds all interfaces (`0.0.0.0` and `::`) so the socket survives DHCP address changes, and closes any connection before the TLS handshake unless its source address is private IPv4 (`10/8`, `172.16/12`, `192.168/16`), link-local (`169.254/16`, `fe80::/10`), IPv6 ULA (`fc00::/7`), or loopback.
- `"tailscale"`: binds all interfaces (`0.0.0.0` and `::`) so the socket survives Tailscale IP changes, and closes any connection before the TLS handshake unless its source address is in Tailscale's CGNAT (`100.64.0.0/10`), Tailscale IPv6 (`fd7a:115c:a1e0::/48`), or loopback.
- `"all"`: `0.0.0.0` and `::` with no peer IP filter. Protection comes from TLS and the API key. The daemon never binds all interfaces silently.
- One explicit IPv4 or IPv6 address (for example `"100.64.0.1"`). `oiu doctor` warns if a fixed address no longer belongs to any local interface on this Mac.

In `"lan"`, `"tailscale"` and `"all"` modes the port is open on every interface while the daemon refuses peers outside the mode; the macOS firewall prompt may name `oiu` once.

Every request on the HTTPS port needs `Authorization: Bearer KEY` (or `x-api-key: KEY` on Anthropic endpoints). A missing or wrong key gets HTTP 401 and logs `request refused: 401` without the key. After 10 failed authentication attempts from the same peer IP within 60 seconds, the daemon returns HTTP 429 (`rate_limit_exceeded`) with a `Retry-After` header and rate-limits failure log lines until the window clears or a valid key succeeds.

### Per-device API keys

The API key file (`~/.config/oiu/api-key`, mode `0600`) accepts both legacy single-line keys (`KEY`) and multi-line named entries (`LABEL:KEY`), matched in constant time across every entry:

```sh
oiu remote keys add laptop     # generates a 256-bit key, prints it once, reloads live
oiu remote keys list           # lists labels only (never prints secrets)
oiu remote keys revoke laptop  # removes the device key and reloads live via SIGHUP
```

With the [LaunchAgent](getting-started.md#run-on-demand), launchd creates one socket per resolved address and starts the daemon on demand; run `oiu install` again after editing `[tls]` or `[http]` by hand.

## Plain HTTP for local programs

For programs on the same Mac that cannot speak TLS or Unix sockets, enable `[http]` in `~/.config/oiu/config.toml`:

```toml
[http]
port = 8080
api_key_file = "~/.config/oiu/api-key"
```

- When `http.insecure_address` is unset, the plain HTTP listener binds `loopback` (`127.0.0.1` and `::1`) only.
- It requires an API key (`http.api_key_file`, or `tls.api_key_file` when `[tls]` is also configured).
- To stop web pages in a browser from reaching localhost, the plain HTTP listener refuses any request that carries an `Origin` header with HTTP 403, and on loopback refuses any request whose `Host` header is not `localhost`, `127.0.0.1`, or `[::1]` (blocking DNS rebinding) with HTTP 403.

### Plain HTTP on the network (opt-in insecure)

If a program on another device cannot speak TLS or trust a custom certificate, you can explicitly set `http.insecure_address` to `"tailscale"`, `"lan"`, `"all"`, or an explicit IP address. The key remains required and `Origin` headers remain refused, but the API key and conversation text travel without TLS. On `"tailscale"`, WireGuard encrypts the traffic anyway, so plain HTTP there is reasonable. On a local network (`"all"` or a LAN IP), avoid `http.insecure_address` and prefer HTTPS with `oiu remote enable --lan`.

## Connect uio

On another Mac, with the API key in an environment variable:

```sh
uio settings set providers.remote.protocol openai-chat providers.remote.base_url https://my-mac.tailnet.ts.net:8443/v1 providers.remote.api_key_env OIU_API_KEY providers.remote.chat.cache_key standard
uio models remote
```

An HTTPS or HTTP base URL is used as given, so it must end in `/v1`. Anyone with the API key can use the model and send it conversation content; keep the key file at mode `0600`. [SECURITY.md](../SECURITY.md) describes each listener's access control and how to report a vulnerability.

## Without HTTPS (SSH forwarding)

SSH can forward the Unix socket instead. Then no certificate and no API key are needed:

```sh
ssh -L /tmp/oiu.sock:/Users/NAME/run/oiu.sock my-mac
```

uio then uses `unix:///tmp/oiu.sock` as its base URL.
