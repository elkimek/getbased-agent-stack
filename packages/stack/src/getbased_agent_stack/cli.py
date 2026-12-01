"""getbased-stack — orchestration CLI.

Subcommands:
  init           — interactive one-time setup: API key, systemd units
  install        — install/refresh the bundled systemd user units
  uninstall      — stop, disable, and remove the systemd units
  status         — show env file, units, and linger state
  set KEY=VALUE  — upsert a single var in the shared env file
  mcp-config CLIENT — print the MCP client config snippet
  version        — print installed package versions
  info / serve / everything else → delegate to the `lens` CLI

Deliberate zero-dep: argparse + stdlib only. No typer, no click, no
python-dotenv. The env file format is simple enough that we own it.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import secrets
import shutil
import subprocess
import sys
from pathlib import Path

from . import env_file, mcp_configs, units


# ── helpers ───────────────────────────────────────────────────────────


def _default_api_key_file() -> Path:
    xdg = os.environ.get("XDG_DATA_HOME") or os.path.expanduser("~/.local/share")
    return Path(xdg) / "getbased" / "lens" / "api_key"


def _ensure_api_key(path: Path) -> str:
    """Generate a key if missing; return the key text either way. Mode 0600."""
    if path.exists():
        return path.read_text(encoding="utf-8").strip()
    path.parent.mkdir(parents=True, exist_ok=True)
    key = secrets.token_urlsafe(32)
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        # A concurrent initializer won; retain its key instead of rotating
        # credentials behind the already-starting services.
        return path.read_text(encoding="utf-8").strip()
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        stream.write(key + "\n")
    return key


def _prompt(msg: str, default: str = "", secret: bool = False) -> str:
    """Non-intrusive readline prompt. Treats EOF/Ctrl-D as 'use default'."""
    suffix = f" [{default}]" if default else ""
    try:
        if secret:
            import getpass

            answer = getpass.getpass(f"{msg}{suffix}: ")
        else:
            answer = input(f"{msg}{suffix}: ")
    except EOFError:
        return default
    return answer.strip() or default


def _display_value(key: str, value: str) -> str:
    """Mask only actual secrets (a variable NAMED token/key/secret/password).
    Keys like LENS_API_KEY_FILE that hold a path, not a secret, show verbatim."""
    upper = key.upper()
    # Values that end with _FILE or _PATH are filesystem paths — show them.
    if upper.endswith(("_FILE", "_PATH", "_DIR", "_HOME", "_URL")):
        return value
    if any(upper.endswith("_" + s) or upper == s for s in ("TOKEN", "KEY", "SECRET", "PASSWORD")):
        return "****" + value[-4:] if len(value) > 4 else "****"
    return value


def _yesno(msg: str, default: bool = True) -> bool:
    suffix = "[Y/n]" if default else "[y/N]"
    try:
        ans = input(f"{msg} {suffix}: ").strip().lower()
    except EOFError:
        return default
    if not ans:
        return default
    return ans in ("y", "yes")


# ── subcommand implementations ────────────────────────────────────────


def cmd_init(args: argparse.Namespace) -> int:
    # --yes / -y runs the full flow with defaults and no prompts. Intended
    # for scripted installs (curl | bash) where stdin is unavailable and
    # the EOF-returns-default path still triggers a getpass echo warning.
    non_interactive = getattr(args, "yes", False)
    local_only = getattr(args, "local_only", False)

    print("getbased-stack init — one-time setup")
    if non_interactive:
        print("Running non-interactive (--yes) — takes default answers on every prompt.")
    print(
        "Writes ~/.config/getbased/env, (optionally) installs + starts systemd\n"
        "user units for rag and dashboard. Idempotent: safe to re-run."
    )
    print()

    # 1. Agent Access secrets (optional)
    existing = env_file.read_env_file()
    current_token = existing.get("GETBASED_TOKEN", "")
    current_context_key = existing.get("GETBASED_AGENT_CONTEXT_KEY", "")
    masked = "****" + current_token[-4:] if current_token else "(unset)"
    key_masked = "****" + current_context_key[-4:] if current_context_key else "(unset)"
    print(f"[1/4] Agent Access token + context key (token: {masked}, key: {key_masked})")
    token = current_token
    context_key = current_context_key
    gateway = existing.get("GETBASED_GATEWAY", "")
    setup_code = (getattr(args, "setup", "") or "").strip()
    if setup_code:
        try:
            setup_values = _decode_setup_payload(setup_code)
        except ValueError as e:
            print(f"Invalid setup: {e}", file=sys.stderr)
            return 2
        token = setup_values["token"]
        context_key = setup_values["context_key"]
        gateway = setup_values["gateway"]
        print("  setup code accepted — Agent Access credentials will be stored.")
    elif token and context_key:
        print("  existing Agent Access credentials found — keeping them.")
    elif local_only:
        print(
            "  no complete Agent Access credentials yet — continuing local-only. "
            "Blood-work Agent Access tools stay disabled until you run "
            "`getbased-stack connect hermes --setup gbsetup_v1_…` or rerun "
            "`getbased-stack init --setup gbsetup_v1_…`."
        )
    elif non_interactive:
        print(
            "  Agent Access setup code required for non-interactive first-run setup. "
            "Pass `--setup gbsetup_v1_…`, or add `--local-only` to install only "
            "rag/dashboard without Agent Access."
        )
        return 2
    else:
        print(
            "  Agent Access setup code required for full first-run setup. Rerun "
            "with `getbased-stack init --setup gbsetup_v1_…`, or pass "
            "`--local-only` if you only want rag/dashboard without Agent Access."
        )
        return 2

    # 2. API key
    key_path = Path(existing.get("LENS_API_KEY_FILE", str(_default_api_key_file())))
    print(f"\n[2/4] rag API key file ({key_path})")
    if key_path.exists():
        print("  existing key found — reusing (init is idempotent).")
    else:
        print("  no key found — one will be generated on first service start.")
    key_value = _ensure_api_key(key_path)
    print(f"  key ready (length {len(key_value)} chars, mode 0600)")

    # 3. write env file
    print("\n[3/4] writing ~/.config/getbased/env")
    merged = {**existing}
    merged["GETBASED_STACK_MANAGED"] = "1"
    if token:
        merged["GETBASED_TOKEN"] = token
    if context_key:
        merged["GETBASED_AGENT_CONTEXT_KEY"] = context_key
    if gateway:
        merged["GETBASED_GATEWAY"] = gateway
    merged["LENS_API_KEY_FILE"] = str(key_path)
    merged.setdefault("LENS_URL", "http://127.0.0.1:8322")
    path = env_file.write_env_file(merged)
    print(f"  wrote {path} (mode 0600)")

    # 4. install units
    print("\n[4/4] install systemd user units?")
    install_units = True if non_interactive else _yesno(
        "install + start getbased-rag + getbased-dashboard?", default=True
    )
    if install_units:
        mgr = units.UnitManager()
        for line in mgr.install(enable=True, start=True):
            print(f"  {line}")
    else:
        print("  skipped — run `getbased-stack install` later to enable.")

    # 5. linger check
    print("\n── Post-install ──")
    _print_linger_hint(strict=False)

    # 6. MCP config pointers
    if token and context_key:
        print("\nAgent Access credentials are configured ✓")
        print("  Generate or refresh client config with:")
        for client in mcp_configs.SUPPORTED_CLIENTS:
            print(f"    getbased-stack mcp-config {client}")
    else:
        print("\nNext steps for Agent Access:")
        print("  1. In getbased, enable Cross-device Sync and Agent Access.")
        print("  2. Copy the private setup code from Settings → Agent Access.")
        print("  3. Store it here and register your MCP client with:")
        print("     getbased-stack connect hermes --setup gbsetup_v1_...")
        print("  4. Or generate a manual client config with:")
        for client in mcp_configs.SUPPORTED_CLIENTS:
            print(f"     getbased-stack mcp-config {client}")

    return 0


def _print_linger_hint(strict: bool) -> None:
    # If systemctl isn't even available, the linger question is moot —
    # we've already printed a clearer "systemd not available, unit files
    # written but not activated" message above. Adding "services will
    # stop on logout" here would mislead (there aren't any services).
    if shutil.which("systemctl") is None:
        return
    user = os.environ.get("USER", "")
    if not user:
        return
    try:
        linger_on = units.has_linger(user)
    except FileNotFoundError:
        # loginctl not on PATH (uncommon but possible in minimal containers)
        print("  loginctl not found — cannot check linger status.")
        return
    gui = units.is_gui_session()
    if linger_on:
        print("  linger: enabled ✓ (services will survive logout + reboot)")
        return
    # Not on.
    if gui:
        # Laptop with GUI login — user will be logged in when they use this,
        # so linger is nice-to-have, not blocking.
        print("  linger: off (fine for laptops; services only run while you're logged in)")
        print(f"         enable with: sudo loginctl enable-linger {user}")
        return
    # Headless + no linger = services die on logout. This is the "silent
    # breakage after reboot" failure mode.
    print("  ⚠ linger: off AND no GUI session detected (headless).")
    print(f"    Without linger, rag + dashboard will stop as soon as this SSH session ends.")
    print(f"    Run this once, then re-enable with `systemctl --user start getbased-rag.service`:")
    print(f"      sudo loginctl enable-linger {user}")


def cmd_install(args: argparse.Namespace) -> int:
    mgr = units.UnitManager()
    for line in mgr.install(enable=not args.no_enable, start=not args.no_start):
        print(line)
    _print_linger_hint(strict=False)
    return 0


def cmd_uninstall(args: argparse.Namespace) -> int:
    mgr = units.UnitManager()
    for line in mgr.uninstall():
        print(line)
    if args.delete_env:
        p = env_file.env_file_path()
        if p.exists():
            p.unlink()
            print(f"removed {p}")
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    # env file
    path = env_file.env_file_path()
    if path.exists():
        data = env_file.read_env_file(path)
        keys = sorted(data.keys())
        print(f"env file: {path}  ({len(keys)} keys)")
        for k in keys:
            print(f"  {k}={_display_value(k, data[k])}")
    else:
        print(f"env file: {path} (not present — run `getbased-stack init`)")

    # systemd units
    print("\nunits:")
    mgr = units.UnitManager()
    try:
        for svc in mgr.status():
            flags = []
            flags.append("installed" if svc["installed"] else "not installed")
            flags.append("enabled" if svc["enabled"] else "not enabled")
            flags.append("active" if svc["active"] else "inactive")
            print(f"  {svc['name']}: {', '.join(flags)}")
    except FileNotFoundError:
        print("  systemctl not found — cannot check unit status.")

    # linger
    print()
    _print_linger_hint(strict=False)
    return 0


def cmd_set(args: argparse.Namespace) -> int:
    if "=" not in args.assignment:
        print("usage: getbased-stack set KEY=VALUE", file=sys.stderr)
        return 2
    key, _, value = args.assignment.partition("=")
    key = key.strip()
    value = value.strip()
    try:
        path = env_file.set_env_var(key, value)
    except ValueError as e:
        print(f"Invalid assignment: {e}", file=sys.stderr)
        return 2
    print(f"{key} updated in {path}")
    # If rag/dashboard are running, they'll pick up the change on next
    # restart — remind the user.
    print("restart services to apply: systemctl --user restart getbased-rag getbased-dashboard")
    return 0


def cmd_mcp_config(args: argparse.Namespace) -> int:
    try:
        snippet = mcp_configs.emit(args.client)
    except ValueError as e:
        print(str(e), file=sys.stderr)
        return 2
    print(snippet, end="")
    return 0


def _decode_setup_payload(setup: str) -> "dict[str, str]":
    prefix = "gbsetup_v1_"
    if not setup.startswith(prefix):
        raise ValueError("setup code must start with gbsetup_v1_")
    raw = setup[len(prefix):].strip()
    if not raw:
        raise ValueError("empty setup payload")
    padded = raw + "=" * (-len(raw) % 4)
    try:
        data = json.loads(base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8"))
    except Exception as exc:
        raise ValueError("setup payload is not valid base64url JSON") from exc
    if not isinstance(data, dict) or data.get("version") != 1:
        raise ValueError("unsupported setup payload version")
    token = str(data.get("token") or "").strip()
    context_key = str(data.get("contextKey") or data.get("context_key") or "").strip()
    gateway = str(data.get("gateway") or "https://sync.getbased.health").strip()
    if not token:
        raise ValueError("setup payload is missing token")
    if not context_key:
        raise ValueError("setup payload is missing contextKey")
    if not gateway.startswith(("https://", "http://")):
        raise ValueError("gateway must be an http(s) URL")
    for field_name, field_val in (("token", token), ("contextKey", context_key), ("gateway", gateway)):
        if any(ch in field_val for ch in ("\n", "\r", "\x00")):
            raise ValueError(f"setup payload {field_name} contains invalid control characters")
    return {"token": token, "context_key": context_key, "gateway": gateway}


def _run_checked(cmd: "list[str]", label: str, *, required: bool = True, input_text: str | None = None) -> bool:
    try:
        res = subprocess.run(cmd, text=True, input=input_text, capture_output=True, check=False)
    except FileNotFoundError:
        if required:
            print(f"{label} failed: command not found: {cmd[0]}", file=sys.stderr)
        else:
            print(f"  skipped {label}: command not found: {cmd[0]}")
        return False
    if res.returncode == 0:
        return True
    msg = (res.stderr or res.stdout or "").strip()
    if required:
        print(f"{label} failed ({res.returncode})" + (f": {msg}" if msg else ""), file=sys.stderr)
    else:
        print(f"  skipped {label}: command exited {res.returncode}" + (f" ({msg})" if msg else ""))
    return False


def _process_tree_contains_hermes() -> bool:
    """True when this command is running inside a Hermes-managed child process.

    Restarting Hermes from a command spawned by the running gateway can SIGTERM
    the setup process before it reports success. A normal SSH/shell terminal on
    the same host will not have `hermes` in its parent process tree, so the
    one-paste setup still performs the restart there.
    """
    if os.environ.get("GETBASED_STACK_ASSUME_HERMES_CHILD") == "1":
        return True
    if os.environ.get("GETBASED_STACK_ASSUME_HERMES_CHILD") == "0":
        return False
    pid = os.getppid()
    seen: set[int] = set()
    while pid > 1 and pid not in seen:
        seen.add(pid)
        proc = Path("/proc") / str(pid)
        try:
            comm = (proc / "comm").read_text(errors="ignore").strip().lower()
            cmdline = (proc / "cmdline").read_text(errors="ignore").replace("\x00", " ").lower()
            if comm == "hermes" or "hermes" in cmdline:
                return True
            stat = (proc / "stat").read_text(errors="ignore")
            # /proc/<pid>/stat format: pid (comm) state ppid ...; comm may contain
            # spaces, so split after the final ')'.
            rest = stat.rsplit(")", 1)[1].strip().split()
            pid = int(rest[1]) if len(rest) > 1 else 1
        except Exception:
            return False
    return False


def _maybe_restart_hermes_gateway(hermes: str, *, no_restart: bool) -> None:
    if no_restart:
        print("• Hermes gateway restart skipped by --no-restart. Run it manually after setup if Hermes is already running.")
        return
    if _process_tree_contains_hermes():
        print("• Hermes gateway restart skipped because this setup is running inside Hermes. Restart Hermes from an external shell after this command finishes.")
        return
    if _run_checked([hermes, "gateway", "restart"], "Hermes gateway restart", required=False):
        print("✓ Hermes gateway restart requested")
    else:
        print("• Restart Hermes manually if it is already running: hermes gateway restart")


def cmd_connect(args: argparse.Namespace) -> int:
    client = args.client
    try:
        setup = _decode_setup_payload(args.setup)
    except ValueError as e:
        print(f"Invalid setup: {e}", file=sys.stderr)
        return 2

    current = env_file.read_env_file()
    current["GETBASED_STACK_MANAGED"] = "1"
    current["GETBASED_TOKEN"] = setup["token"]
    current["GETBASED_AGENT_CONTEXT_KEY"] = setup["context_key"]
    current["GETBASED_GATEWAY"] = setup["gateway"]
    current.setdefault("LENS_URL", "http://127.0.0.1:8322")
    path = env_file.write_env_file(current)
    print(f"✓ Agent Access credentials stored in {path} (mode 0600)")

    mcp_cmd = shutil.which("getbased-mcp") or "getbased-mcp"

    if client == "hermes":
        hermes = shutil.which("hermes")
        if not hermes:
            print("Hermes CLI not found on PATH. Install Hermes or paste `getbased-stack mcp-config hermes` manually.", file=sys.stderr)
            return 1
        add_cmd = [
            hermes, "mcp", "add", "getbased",
            "--command", mcp_cmd,
            "--env", "GETBASED_STACK_MANAGED=1",
        ]
        if not _run_checked(add_cmd, "Hermes MCP registration", input_text="y\ny\n"):
            return 1
        print("✓ Hermes MCP server registered")
        if _run_checked([hermes, "mcp", "test", "getbased"], "Hermes MCP test", required=False):
            print("✓ Connection test passed")
        else:
            print("• Connection test skipped/failed; run `hermes mcp test getbased` after restarting Hermes.")
        _maybe_restart_hermes_gateway(hermes, no_restart=args.no_restart)
        print("Done. Ask Hermes: “Read my getbased profile.”")
        return 0

    print(f"Stored Agent Access credentials. Generate/paste this client config next: getbased-stack mcp-config {client}")
    return 0


def cmd_version(args: argparse.Namespace) -> int:
    try:
        import importlib.metadata as md

        import getbased_agent_stack

        print(f"getbased-agent-stack {getbased_agent_stack.__version__}")
        for pkg in ("getbased-mcp", "getbased-rag", "getbased-dashboard"):
            try:
                print(f"  {pkg} {md.version(pkg)}")
            except md.PackageNotFoundError:
                print(f"  {pkg} (not installed)")
        return 0
    except ImportError as e:
        print(f"Missing dependency: {e}", file=sys.stderr)
        return 1


def _delegate_to_lens(argv: "list[str]") -> int:
    """Historical behavior: unknown subcommands fall through to `lens`
    so the user can do `getbased-stack serve` / `info` / `ingest` without
    needing to remember a separate binary."""
    try:
        from lens.cli import app as lens_app

        sys.argv = ["lens"] + argv
        try:
            lens_app()
            return 0
        except SystemExit as e:
            return int(e.code or 0)
    except ImportError:
        print(
            "getbased-rag not installed — install with "
            "`pipx install getbased-agent-stack[full]`",
            file=sys.stderr,
        )
        return 1


# ── argparse wiring ───────────────────────────────────────────────────


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="getbased-stack",
        description=(
            "One-command orchestrator for the getbased agent stack. "
            "Use `init` for first-time setup."
        ),
    )
    sub = p.add_subparsers(dest="command")

    pinit = sub.add_parser(
        "init", help="Interactive one-time setup (API key, units)."
    )
    pinit.add_argument(
        "-y",
        "--yes",
        action="store_true",
        help="Non-interactive: take defaults on every prompt. Use for scripted installs.",
    )
    pinit.add_argument(
        "--setup",
        default="",
        help="Private gbsetup_v1_... setup code from getbased Settings → Agent Access.",
    )
    pinit.add_argument(
        "--local-only",
        action="store_true",
        help="Install rag/dashboard without Agent Access credentials; run connect later.",
    )

    pi = sub.add_parser("install", help="Install + start the systemd user units.")
    pi.add_argument("--no-enable", action="store_true", help="Copy files only; don't enable.")
    pi.add_argument("--no-start", action="store_true", help="Enable but don't start now.")

    pu = sub.add_parser("uninstall", help="Stop, disable, and remove the systemd units.")
    pu.add_argument(
        "--delete-env",
        action="store_true",
        help="Also delete ~/.config/getbased/env (keeps API key + data).",
    )

    sub.add_parser("status", help="Show env file, unit state, linger.")

    ps = sub.add_parser("set", help="Upsert a single key in the shared env file.")
    ps.add_argument("assignment", help="KEY=VALUE")

    pm = sub.add_parser("mcp-config", help="Print an MCP client config snippet.")
    pm.add_argument(
        "client",
        choices=mcp_configs.SUPPORTED_CLIENTS,
        help="Which client to emit for.",
    )

    pc = sub.add_parser("connect", help="Store an Agent Access setup code and configure a client.")
    pc.add_argument(
        "client",
        choices=mcp_configs.SUPPORTED_CLIENTS,
        help="Which client to configure.",
    )
    pc.add_argument(
        "--setup",
        required=True,
        help="Private gbsetup_v1_... setup code copied from getbased Settings → Agent Access.",
    )
    pc.add_argument(
        "--no-restart",
        action="store_true",
        help="Do not try to restart Hermes gateway after registering the MCP server.",
    )

    sub.add_parser("version", help="Print installed package versions.")

    return p


COMMANDS = {
    "init": cmd_init,
    "install": cmd_install,
    "uninstall": cmd_uninstall,
    "status": cmd_status,
    "set": cmd_set,
    "mcp-config": cmd_mcp_config,
    "connect": cmd_connect,
    "version": cmd_version,
}


def main(argv: "list[str] | None" = None) -> int:
    argv = argv if argv is not None else sys.argv[1:]

    # Fast path: no args → show our help, not lens's.
    if not argv or argv[0] in ("-h", "--help", "help"):
        build_parser().print_help()
        return 0

    # New commands take priority; everything else falls through to lens
    # (preserves the old thin-wrapper behavior for `serve`, `info`, etc).
    if argv[0] in COMMANDS:
        args = build_parser().parse_args(argv)
        return COMMANDS[args.command](args)

    return _delegate_to_lens(argv)


if __name__ == "__main__":
    sys.exit(main())
