#!/bin/bash
# Rebuild the DSH agent images used by bench/qwen4/agent_eval.py, with the exact recipe of the original 2026-11-16 build
# (Codex session rollout-2026-11-15T22-21-49, F:\MODELS\dsh-bonsai-benchmark) - the images were removed in the 2026-12-05
# approved Docker cleanup; the six frozen qah64-* SWE-bench task images and node:24-slim were kept and are reused as-is.
#   1. qah-bonsai-dsh-requests = qah64-psf-requests-1142 + node 24 (/usr/local from node:24-slim) + npm @deepseek-ai/dsh@0.2.2-rc.1
#   2. qah-bonsai-dsh-ready    = (1) after one `dsh --profile headless --help` with DSH_HOME=/opt/dshhome (initialises the home), committed
#   3. qah-bonsai-dsh-taskN    = frozen task image N + /usr/local and /opt/dshhome copied from (2)   (bench/bonsai_dsh.py recipe)
REPO=${REPO:?set REPO to the ENGINEatHome checkout (Git Bash path)}
set -e
D=F:/q4lab/agent-eval/dsh-image; cd $REPO
printf 'FROM node:24-slim AS node\nFROM qah64-psf-requests-1142:latest\nCOPY --from=node /usr/local/ /usr/local/\nRUN npm install --global --no-audit --no-fund @deepseek-ai/dsh@0.2.2-rc.1\nWORKDIR /workspace\n' > $D/Dockerfile
docker build -t qah-bonsai-dsh-requests -f $D/Dockerfile $D
docker rm -f qah-dsh-setup >/dev/null 2>&1 || true
# DSH 0.2.2-rc.1 no longer creates DSH_HOME on --help (2026-12-08 rebuild); create it so the task images' COPY works.
# agent_eval.py bind-mounts the profile patch into /opt/dshhome/profiles/headless/ at run time.
docker create --name qah-dsh-setup -e DSH_HOME=/opt/dshhome qah-bonsai-dsh-requests sh -c 'mkdir -p /opt/dshhome && dsh --profile headless --help' >/dev/null
docker start -a qah-dsh-setup > $D/dsh-help.txt
docker commit qah-dsh-setup qah-bonsai-dsh-ready; docker rm qah-dsh-setup
for i in 1 2 3 4 5; do
  read img iid < <(py -3 -c "import json;t=json.load(open('bench/results/campaign-64k/tasks/manifest.json'))['tasks'][$i];print(t['image'],t['image_id'])" | tr -d '\r')
  [ "$(docker image inspect $img --format '{{.Id}}')" = "$iid" ] || { echo "frozen image $img digest mismatch"; exit 1; }
  printf "FROM qah-bonsai-dsh-ready AS dsh\nFROM $img\nCOPY --from=dsh /usr/local/ /usr/local/\nCOPY --from=dsh /opt/dshhome/ /opt/dshhome/\nWORKDIR /workspace\n" > $D/Dockerfile.task$i
  docker build -t qah-bonsai-dsh-task$i -f $D/Dockerfile.task$i $D
done
docker run --rm qah-bonsai-dsh-ready sh -c 'node --version; npm ls -g --depth=0; npm ls -g --all 2>/dev/null | sha256sum' > $D/versions.txt
docker images --format '{{.Repository}}:{{.Tag}} {{.ID}} {{.Size}}' | grep -E 'qah' >> $D/versions.txt
cat $D/versions.txt
