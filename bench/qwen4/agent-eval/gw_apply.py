"""Apply a gateway profile (admin key read on the server over ssh, never stored here)."""
import json, subprocess, sys
K = 'C:/Users/rhihi/Documents/ChatGPT/MARVIN/.homelab-access'
prof = sys.argv[1]
cmd = ("cd ~/llm/serving && python3 -c \"import json,urllib.request;c=json.load(open('config.json'));k=json.load(open('credentials.json'));"
       "r=urllib.request.Request('http://127.0.0.1:%s/admin/profile/apply'%c['port'],json.dumps({'profile':'" + prof + "'}).encode(),"
       "{'Authorization':'Bearer '+k['admin'],'Content-Type':'application/json'});d=json.load(urllib.request.urlopen(r,timeout=900));"
       "print(d['model']['state'],d['model']['model_id'],d['profile']['applied'])\"")
r = subprocess.run(['ssh', '-i', K + '/codex_homelab_user', '-o', 'UserKnownHostsFile=' + K + '/homelab_known_hosts_new', '-o', 'BatchMode=yes',
                    'marvin@192.168.1.90', cmd], capture_output=True, text=True, stdin=subprocess.DEVNULL)
print(r.stdout.strip() or r.stderr.strip()[-300:])
