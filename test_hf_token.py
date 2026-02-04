#!/usr/bin/env python3
"""Test HuggingFace token validity."""

import os
from huggingface_hub import HfApi

def test_token():
    token = os.getenv('HF_TOKEN')
    if not token:
        print("HF_TOKEN environment variable not set")
        return False

    print(f"Testing token: {token[:10]}...")
    api = HfApi(token=token)

    try:
        user = api.whoami()
        print(f"[OK] Authenticated as: {user['name']}")
        return True
    except Exception as e:
        print(f"[FAIL] Token validation failed: {e}")
        return False

if __name__ == "__main__":
    test_token()
