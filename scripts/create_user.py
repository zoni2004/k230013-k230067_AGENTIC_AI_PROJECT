"""Provision a teacher or administrator account from a local trusted terminal."""
import argparse
from getpass import getpass

from taleemai import auth, store


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("username")
    parser.add_argument("--role", required=True, choices=("teacher", "admin"))
    args = parser.parse_args()

    password = getpass("Password (minimum 12 characters): ")
    confirmation = getpass("Confirm password: ")
    if password != confirmation:
        parser.error("passwords do not match")
    try:
        user = auth.provision_staff(args.username, password, args.role)
    except store.UserExistsError:
        parser.error("username is already registered")
    except ValueError as exc:
        parser.error(str(exc))
    print(f"Provisioned {user['role']} account: {user['username']}")


if __name__ == "__main__":
    main()
