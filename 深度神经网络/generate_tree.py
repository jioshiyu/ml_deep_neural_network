#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
generate_tree.py

Print the directory tree of the current project, skipping common
unnecessary folders (e.g., __pycache__, .venv, outputs, data, etc.)

Usage:
    python generate_tree.py                    # prints tree of current directory
    python generate_tree.py /path/to/project   # prints tree of specified path

Optionally, pipe the output to a file:
    python generate_tree.py > tree.txt
"""

import os
import sys

# Directories and patterns to ignore (case-sensitive)
IGNORE_DIRS = {
    '__pycache__',
    '.venv',
    'venv',
    'env',
    '.git',
    'outputs',
    'data',
    '.idea',
    '.vscode',
    '.pytest_cache',
    '.mypy_cache',
    '.ipynb_checkpoints',
    'logs',
    'dist',
    'build',
    '*.egg-info',
}


def should_ignore(name: str) -> bool:
    """Return True if the file/directory should be ignored."""
    # Ignore hidden files/directories (starting with '.')
    if name.startswith('.'):
        return True
    # Ignore exact matches
    if name in IGNORE_DIRS:
        return True
    # Wildcard check (optional)
    if name.endswith('.egg-info'):
        return True
    return False


def print_tree(startpath: str, indent: str = '', prefix: str = ''):
    """
    Recursively print directory tree, skipping ignored items.
    """
    # Get sorted list of items
    try:
        items = sorted(os.listdir(startpath))
    except PermissionError:
        print(f"{prefix}{indent}??? (Permission denied)")
        return

    # Filter out ignored items
    items = [item for item in items if not should_ignore(item)]

    # Print each item
    for i, item in enumerate(items):
        path = os.path.join(startpath, item)
        is_last = (i == len(items) - 1)
        connector = '└── ' if is_last else '├── '

        # Print current item
        print(f"{prefix}{connector}{item}")

        # If it's a directory, recurse
        if os.path.isdir(path):
            extension = '    ' if is_last else '│   '
            print_tree(path, indent, prefix + extension)


def main():
    # Determine root directory
    root = sys.argv[1] if len(sys.argv) > 1 else '.'

    # Print header
    print(f"{os.path.abspath(root)}/")
    print_tree(root)


if __name__ == '__main__':
    main()
