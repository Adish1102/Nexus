"""Operator CLI for API users (Task 7.6 / ADR-038).

    uv run python -m nexus.api.user_admin create-user <username> --role admin
    uv run python -m nexus.api.user_admin set-password <username>
    uv run python -m nexus.api.user_admin list-users

Passwords are read with getpass (never as a command-line argument — argv is
visible to other processes) and are hashed with stdlib scrypt before storage.
User management is CLI-only by design: there is deliberately no HTTP endpoint
that can create or modify users (see ADR-038).
"""

from __future__ import annotations

import argparse
import getpass
import sys

from nexus.api.core.auth import ROLES
from nexus.api.services import users as users_service


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m nexus.api.user_admin",
        description="Manage NEXUS API users (auth.users).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    create = sub.add_parser("create-user", help="create a new API user")
    create.add_argument("username")
    create.add_argument(
        "--role", required=True, choices=ROLES, help="authorization role"
    )

    rotate = sub.add_parser("set-password", help="rotate an existing user's password")
    rotate.add_argument("username")

    sub.add_parser("list-users", help="list usernames and roles (never hashes)")

    return parser


def _read_password(confirm: bool) -> str:
    password = getpass.getpass("Password: ")
    if confirm and password != getpass.getpass("Confirm password: "):
        raise ValueError("passwords do not match")
    return password


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "create-user":
            password = _read_password(confirm=True)
            users_service.create_user(args.username, args.role, password)
            print(f"created user {args.username} with role {args.role}")
        elif args.command == "set-password":
            password = _read_password(confirm=True)
            if users_service.set_password(args.username, password):
                print(f"password updated for {args.username}")
            else:
                print(f"no such user: {args.username}", file=sys.stderr)
                return 1
        elif args.command == "list-users":
            rows = users_service.list_users()
            if not rows:
                print("no users — create one with create-user")
            for row in rows:
                print(f"{row['username']:<32} {row['role']:<8} {row['created_at']}")
        return 0
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
