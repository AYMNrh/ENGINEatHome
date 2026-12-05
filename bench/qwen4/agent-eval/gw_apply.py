"""Apply a benchmark profile using an operator-supplied gateway and admin key file."""

import argparse
import json
import os
from pathlib import Path
from urllib.request import Request, urlopen


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('profile')
    parser.add_argument('--gateway', default=os.environ.get('ENGINEATHOME_GATEWAY'))
    parser.add_argument('--admin-key-file', type=Path, default=os.environ.get('ENGINEATHOME_ADMIN_KEY_FILE'))
    args = parser.parse_args()
    if not args.gateway or not args.admin_key_file:
        parser.error('provide both a gateway URL and an admin key file')
    key = args.admin_key_file.read_text(encoding='utf-8').strip()
    request = Request(args.gateway.rstrip('/') + '/admin/profile/apply',
                      data=json.dumps({'profile': args.profile}).encode(),
                      headers={'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json'})
    with urlopen(request, timeout=900) as response:
        outcome = json.load(response)
    print(outcome['model']['state'], outcome['model']['model_id'], outcome['profile']['applied'])
