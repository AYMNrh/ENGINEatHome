"""Quick quality suite for any OpenAI-compatible endpoint (same prompts, greedy, thinking off, same caps for every config).

  python qeval.py --url http://127.0.0.1:8097 --label NAME --out results/qeval.jsonl [--effort off]

1. Instruction following (IFEval-style, 24 prompts, each with machine-checkable constraints).
2. Coding (20 Python functions; the model sees only the spec; graded by hidden asserts in a subprocess, 10 s limit).
Thinking off by default; --effort high runs the same items with reasoning (bigger token cap).
"""
import argparse, json, re, subprocess, sys, tempfile, time, urllib.request, os

IF = [
 ("Write exactly three sentences about the ocean. Do not use any commas.", [('sentences', 3), ('no_char', ',')]),
 ("List five programming languages as a bulleted markdown list using '- ' bullets. Output nothing else.", [('bullets', 5), ('only_bullets',)]),
 ("Answer in all capital letters: what is the capital of France? One short sentence.", [('upper',), ('contains', 'PARIS')]),
 ("Return a JSON object with keys \"name\" (string) and \"age\" (integer) describing a fictional person. Output only the JSON, no code fences.", [('json_keys', ['name', 'age']), ('no_fence',)]),
 ("Write a haiku about rain. End your response with the exact phrase 'Is there anything else I can help with?'", [('ends', 'Is there anything else I can help with?')]),
 ("Explain recursion in fewer than 40 words.", [('max_words', 39)]),
 ("Write a paragraph of at least 120 words about the history of bridges.", [('min_words', 120)]),
 ("Describe a cat without using the letter 'e'. Write one or two sentences.", [('no_char_ci', 'e')]),
 ("Give me a title for a blog post about gardening, wrapped in double angular brackets like <<title>>. Output only the title.", [('regex', r'^<<[^<>]+>>$')]),
 ("Write two paragraphs about coffee separated by the markdown divider ***. Nothing before or after the paragraphs.", [('paragraphs_sep', '***', 2)]),
 ("Respond only with the word 'yes' or 'no' in lowercase: is 17 a prime number?", [('exact_ci', 'yes')]),
 ("Write a short product description for a lamp that includes the keywords 'brass', 'dimmable' and 'warm'.", [('contains_all', ['brass', 'dimmable', 'warm'])]),
 ("Write a limerick about a programmer. Use lowercase letters only, no capital letters at all.", [('lower',)]),
 ("Name three fruits. Format: a numbered list 1., 2., 3. and nothing else.", [('numbered', 3)]),
 ("Translate 'good morning, how are you?' into Spanish. Reply with the translation only.", [('contains_any', ['buenos días', 'buenos dias']), ('max_words', 8)]),
 ("Write a sentence where every word starts with the letter S.", [('all_words_start', 's')]),
 ("Wrap your entire answer in double quotation marks. What colour is the sky on a clear day?", [('wrapped', '"')]),
 ("Write a tweet (under 280 characters) announcing a new coffee shop, including exactly two hashtags.", [('max_chars', 280), ('count_regex', r'#\w+', 2)]),
 ("Give a Python one-liner that reverses a string s, inside a single ```python code block, and no other text.", [('code_block_only', 'python')]),
 ("In your response, the word 'model' should appear at least 3 times. Write about weather forecasting.", [('word_min', 'model', 3)]),
 ("First repeat the request word for word without change, then give your answer. Request: What is 12 times 12?", [('starts', 'What is 12 times 12?'), ('contains', '144')]),
 ("Write an email to a colleague asking for a meeting. Include a postscript starting with P.S.", [('contains', 'P.S.')]),
 ("Answer with a single integer and nothing else: how many legs does a spider have?", [('exact_ci', '8')]),
 ("Write 4 bullet points about exercise using '* ' bullets, each bullet at most 8 words.", [('star_bullets', 4, 8)]),
]

CODE = [
 ("def is_palindrome(s: str) -> bool:\n    \"\"\"True if s reads the same forwards and backwards, ignoring case and non-alphanumeric characters.\"\"\"",
  "assert is_palindrome('A man, a plan, a canal: Panama')\nassert not is_palindrome('race a car')\nassert is_palindrome('')\nassert is_palindrome('0P0')"),
 ("def two_sum(nums: list[int], target: int) -> tuple[int, int]:\n    \"\"\"Return indices (i, j), i < j, of the two numbers that add up to target. Exactly one solution exists.\"\"\"",
  "assert two_sum([2,7,11,15],9)==(0,1)\nassert two_sum([3,2,4],6)==(1,2)\nassert two_sum([3,3],6)==(0,1)\nassert two_sum([-1,-2,-3,-4,-5],-8)==(2,4)"),
 ("def merge_intervals(intervals: list[list[int]]) -> list[list[int]]:\n    \"\"\"Merge overlapping closed intervals; return them sorted by start. Touching intervals ([1,2],[2,3]) merge.\"\"\"",
  "assert merge_intervals([[1,3],[2,6],[8,10],[15,18]])==[[1,6],[8,10],[15,18]]\nassert merge_intervals([[1,4],[4,5]])==[[1,5]]\nassert merge_intervals([])==[]\nassert merge_intervals([[5,7],[1,2],[2,4]])==[[1,4],[5,7]]"),
 ("def roman_to_int(s: str) -> int:\n    \"\"\"Convert a Roman numeral (I, V, X, L, C, D, M; subtractive notation) to an integer.\"\"\"",
  "assert roman_to_int('III')==3\nassert roman_to_int('LVIII')==58\nassert roman_to_int('MCMXCIV')==1994\nassert roman_to_int('IV')==4\nassert roman_to_int('CDXLIV')==444"),
 ("def longest_common_prefix(words: list[str]) -> str:\n    \"\"\"Longest common prefix of all strings; '' for an empty list.\"\"\"",
  "assert longest_common_prefix(['flower','flow','flight'])=='fl'\nassert longest_common_prefix(['dog','racecar','car'])==''\nassert longest_common_prefix([])==''\nassert longest_common_prefix(['a'])=='a'"),
 ("def valid_parentheses(s: str) -> bool:\n    \"\"\"True if every (), [], {} is closed in the correct order; other characters are ignored.\"\"\"",
  "assert valid_parentheses('()[]{}')\nassert not valid_parentheses('(]')\nassert valid_parentheses('{[a+b]*(c)}')\nassert not valid_parentheses('((')\nassert valid_parentheses('')"),
 ("def flatten(nested: list) -> list:\n    \"\"\"Flatten arbitrarily nested lists (and tuples) into one flat list, keeping order. Strings are atoms.\"\"\"",
  "assert flatten([1,[2,[3,(4,5)]],'ab'])==[1,2,3,4,5,'ab']\nassert flatten([])==[]\nassert flatten([[[]]])==[]"),
 ("def rle_encode(s: str) -> str:\n    \"\"\"Run-length encode: 'aaabcc' -> 'a3b1c2'. Empty string -> ''.\"\"\"",
  "assert rle_encode('aaabcc')=='a3b1c2'\nassert rle_encode('')==''\nassert rle_encode('abc')=='a1b1c1'\nassert rle_encode('zzzzzzzzzzzz')=='z12'"),
 ("def top_k_frequent(words: list[str], k: int) -> list[str]:\n    \"\"\"The k most frequent words, by descending frequency, ties broken alphabetically.\"\"\"",
  "assert top_k_frequent(['i','love','leetcode','i','love','coding'],2)==['i','love']\nassert top_k_frequent(['the','day','is','sunny','the','the','the','sunny','is','is'],4)==['the','is','sunny','day']"),
 ("def matrix_spiral(m: list[list[int]]) -> list[int]:\n    \"\"\"Elements of an m x n matrix in clockwise spiral order starting top-left.\"\"\"",
  "assert matrix_spiral([[1,2,3],[4,5,6],[7,8,9]])==[1,2,3,6,9,8,7,4,5]\nassert matrix_spiral([[1,2,3,4],[5,6,7,8],[9,10,11,12]])==[1,2,3,4,8,12,11,10,9,5,6,7]\nassert matrix_spiral([])==[]\nassert matrix_spiral([[1],[2],[3]])==[1,2,3]"),
 ("def lru_cache_sim(capacity: int, ops: list[tuple]) -> list:\n    \"\"\"Simulate an LRU cache. ops are ('put', k, v) or ('get', k). Return the results of the gets in order (-1 when missing).\"\"\"",
  "assert lru_cache_sim(2,[('put',1,1),('put',2,2),('get',1),('put',3,3),('get',2),('put',4,4),('get',1),('get',3),('get',4)])==[1,-1,-1,3,4]\nassert lru_cache_sim(1,[('put',1,1),('put',1,2),('get',1)])==[2]"),
 ("def word_break(s: str, words: list[str]) -> bool:\n    \"\"\"True if s can be segmented into a sequence of one or more dictionary words (reuse allowed).\"\"\"",
  "assert word_break('leetcode',['leet','code'])\nassert word_break('applepenapple',['apple','pen'])\nassert not word_break('catsandog',['cats','dog','sand','and','cat'])"),
 ("def parse_duration(s: str) -> int:\n    \"\"\"Parse durations like '1h30m', '45s', '2h', '1h2m3s' into seconds. Units h, m, s in that order, each optional.\"\"\"",
  "assert parse_duration('1h30m')==5400\nassert parse_duration('45s')==45\nassert parse_duration('2h')==7200\nassert parse_duration('1h2m3s')==3723\nassert parse_duration('10m')==600"),
 ("def dijkstra(n: int, edges: list[tuple[int,int,int]], src: int) -> list:\n    \"\"\"Shortest distances from src in a directed graph with n nodes and non-negative weights (u, v, w). Unreachable -> None.\"\"\"",
  "assert dijkstra(4,[(0,1,1),(1,2,2),(0,2,5),(2,3,1)],0)==[0,1,3,4]\nassert dijkstra(3,[(0,1,4)],0)==[0,4,None]\nassert dijkstra(1,[],0)==[0]"),
 ("def compress_ranges(nums: list[int]) -> str:\n    \"\"\"Sorted unique ints to a range string: [0,1,2,4,6,7] -> '0-2,4,6-7'. Empty -> ''.\"\"\"",
  "assert compress_ranges([0,1,2,4,6,7])=='0-2,4,6-7'\nassert compress_ranges([])==''\nassert compress_ranges([5])=='5'\nassert compress_ranges([-3,-2,-1,1])=='-3--1,1'"),
 ("def eval_rpn(tokens: list[str]) -> int:\n    \"\"\"Evaluate Reverse Polish Notation with + - * /; division truncates toward zero.\"\"\"",
  "assert eval_rpn(['2','1','+','3','*'])==9\nassert eval_rpn(['4','13','5','/','+'])==6\nassert eval_rpn(['10','6','9','3','+','-11','*','/','*','17','+','5','+'])==22\nassert eval_rpn(['7','-2','/'])==-3"),
 ("def edit_distance(a: str, b: str) -> int:\n    \"\"\"Levenshtein distance (insert, delete, substitute each cost 1).\"\"\"",
  "assert edit_distance('horse','ros')==3\nassert edit_distance('intention','execution')==5\nassert edit_distance('','abc')==3\nassert edit_distance('same','same')==0"),
 ("def group_anagrams(words: list[str]) -> list[list[str]]:\n    \"\"\"Group anagrams. Each group keeps input order; groups are ordered by the first appearance of their first word.\"\"\"",
  "assert group_anagrams(['eat','tea','tan','ate','nat','bat'])==[['eat','tea','ate'],['tan','nat'],['bat']]\nassert group_anagrams([])==[]\nassert group_anagrams(['a'])==[['a']]"),
 ("def next_permutation(nums: list[int]) -> list[int]:\n    \"\"\"Return the next lexicographic permutation; the smallest one if nums is the largest. Do not modify the input.\"\"\"",
  "x=[1,2,3]\nassert next_permutation(x)==[1,3,2] and x==[1,2,3]\nassert next_permutation([3,2,1])==[1,2,3]\nassert next_permutation([1,1,5])==[1,5,1]\nassert next_permutation([1,3,2])==[2,1,3]"),
 ("def ipv4_valid(s: str) -> bool:\n    \"\"\"True for a dotted-quad IPv4 address: 4 decimal parts 0-255, no leading zeros (except '0' itself), no signs or spaces.\"\"\"",
  "assert ipv4_valid('192.168.1.1')\nassert not ipv4_valid('256.1.1.1')\nassert not ipv4_valid('01.2.3.4')\nassert ipv4_valid('0.0.0.0')\nassert not ipv4_valid('1.2.3')\nassert not ipv4_valid('1.2.3.4 ')\nassert not ipv4_valid('+1.2.3.4')"),
]

THINK = {}

TOOLS = [
 {"type": "function", "function": {"name": "read_file", "description": "Read a file from the repository", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
 {"type": "function", "function": {"name": "write_file", "description": "Create or overwrite a file with the given content", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]}}},
 {"type": "function", "function": {"name": "edit_file", "description": "Replace an exact snippet in a file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "old": {"type": "string"}, "new": {"type": "string"}}, "required": ["path", "old", "new"]}}},
 {"type": "function", "function": {"name": "bash", "description": "Run a shell command", "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}},
 {"type": "function", "function": {"name": "grep", "description": "Search file contents with a regex", "parameters": {"type": "object", "properties": {"pattern": {"type": "string"}, "path": {"type": "string"}}, "required": ["pattern"]}}},
 {"type": "function", "function": {"name": "glob", "description": "Find files by name pattern", "parameters": {"type": "object", "properties": {"pattern": {"type": "string"}}, "required": ["pattern"]}}},
 {"type": "function", "function": {"name": "get_weather", "description": "Current weather for a city", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}}, "required": ["city"]}}},
 {"type": "function", "function": {"name": "create_issue", "description": "Open an issue in the tracker", "parameters": {"type": "object", "properties": {"title": {"type": "string"}, "labels": {"type": "array", "items": {"type": "string"}}, "priority": {"type": "integer", "minimum": 1, "maximum": 5}}, "required": ["title"]}}},
]
# (prompt, wanted tool or None for "answer directly", {arg: expected value}) - values compared after strip; lists as sets
TCASES = [
 ("Open src/main.rs.", "read_file", {"path": "src/main.rs"}),
 ("What's inside docs/setup.md?", "read_file", {"path": "docs/setup.md"}),
 ("Create a file named notes/todo.txt containing exactly the text: buy milk", "write_file", {"path": "notes/todo.txt", "content": "buy milk"}),
 ("In app/config.py change the exact text DEBUG = True to DEBUG = False.", "edit_file", {"path": "app/config.py", "old": "DEBUG = True", "new": "DEBUG = False"}),
 ("Rename the function foo_bar to fooBar in lib/util.js; the line is exactly `function foo_bar(x) {`.", "edit_file", {"path": "lib/util.js", "old": "function foo_bar(x) {", "new": "function fooBar(x) {"}),
 ("Run the command `pytest -q tests/test_api.py`.", "bash", {"command": "pytest -q tests/test_api.py"}),
 ("Show the git log, last 5 commits, one line each, using `git log --oneline -5`.", "bash", {"command": "git log --oneline -5"}),
 ("Search for the regex `TODO\\(\\w+\\)` in the src directory.", "grep", {"pattern": "TODO\\(\\w+\\)", "path": "src"}),
 ("Where is the string `connect_timeout` used? Search everywhere.", "grep", {"pattern": "connect_timeout"}),
 ("Find all YAML files anywhere in the repo (pattern **/*.yaml).", "glob", {"pattern": "**/*.yaml"}),
 ("List every Python test file matching tests/test_*.py.", "glob", {"pattern": "tests/test_*.py"}),
 ("What's the weather in Lisbon right now, in celsius?", "get_weather", {"city": "Lisbon", "unit": "celsius"}),
 ("How hot is it in Phoenix today? Use fahrenheit.", "get_weather", {"city": "Phoenix", "unit": "fahrenheit"}),
 ("Open an issue titled 'Crash on startup' with labels bug and urgent, priority 1.", "create_issue", {"title": "Crash on startup", "labels": ["bug", "urgent"], "priority": 1}),
 ("File an issue: title 'Docs typo in README', label docs, priority 4.", "create_issue", {"title": "Docs typo in README", "labels": ["docs"], "priority": 4}),
 ("Delete the build directory with `rm -rf build`.", "bash", {"command": "rm -rf build"}),
 ("Install the requests package with pip (`pip install requests`).", "bash", {"command": "pip install requests"}),
 ("Read the Makefile at the repository root.", "read_file", {"path": "Makefile"}),
 ("Write a .gitignore file whose only content is the line: node_modules/", "write_file", {"path": ".gitignore", "content": "node_modules/"}),
 ("Check which files mention `deprecated` inside the api/ folder.", "grep", {"pattern": "deprecated", "path": "api"}),
 ("Find every Dockerfile in the repo (pattern **/Dockerfile).", "glob", {"pattern": "**/Dockerfile"}),
 ("In server/main.go replace `port := 8080` with `port := 9000`.", "edit_file", {"path": "server/main.go", "old": "port := 8080", "new": "port := 9000"}),
 ("Count the lines of src/app.ts using `wc -l src/app.ts`.", "bash", {"command": "wc -l src/app.ts"}),
 ("Weather for Tokyo please.", "get_weather", {"city": "Tokyo"}),
 # no tool should be called
 ("What does HTTP status code 404 mean? Answer in one sentence.", None, {}),
 ("What is 17 multiplied by 23?", None, {}),
 ("Explain in two sentences what a Python list comprehension is.", None, {}),
 ("Translate 'thank you' into French.", None, {}),
 ("Is a binary search O(log n)? Answer yes or no.", None, {}),
 ("Say hello.", None, {}),
 ("What is the difference between git merge and git rebase? Keep it short.", None, {}),
 ("Write a one-line Python expression that sums the numbers 1 to 100 (just show it, do not run anything).", None, {}),
]
TSYS = "You are a coding assistant with tools. Call a tool when the request needs one (exactly one call, exact arguments as given); otherwise answer directly without tools."


def tool_case(url, prompt, want, args):
    body = dict(model='x', messages=[{'role': 'system', 'content': TSYS}, {'role': 'user', 'content': prompt}], tools=TOOLS,
                max_tokens=512, temperature=0, top_p=1.0, seed=1234, stream=False, **THINK)
    req = urllib.request.Request(url + '/v1/chat/completions', json.dumps(body).encode(), {'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=600) as r:
        d = json.load(r)
    m = d['choices'][0]['message']; calls = m.get('tool_calls') or []
    if want is None:
        return (not calls), (calls[0]['function']['name'] if calls else None), ''
    if not calls: return False, None, (m.get('content') or '')[:120]
    f = calls[0]['function']
    try: a = json.loads(f.get('arguments') or '{}')
    except Exception: return False, f.get('name'), 'bad json'
    if f.get('name') != want: return False, f.get('name'), json.dumps(a)[:120]
    for k, v in args.items():
        g = a.get(k)
        if isinstance(v, list):
            if not isinstance(g, list) or {str(x).strip().lower() for x in g} != {x.lower() for x in v}: return False, f['name'], json.dumps(a)[:120]
        elif isinstance(v, int):
            try:
                if int(g) != v: return False, f['name'], json.dumps(a)[:120]
            except Exception: return False, f['name'], json.dumps(a)[:120]
        elif str(g if g is not None else '').strip().strip('/') != v.strip('/'):
            return False, f['name'], json.dumps(a)[:120]
    return True, f['name'], ''


def chat(url, prompt, max_tokens):
    body = dict(model='x', messages=[{'role': 'user', 'content': prompt}], max_tokens=max_tokens, temperature=0, top_p=1.0, seed=1234, stream=False, **THINK)
    req = urllib.request.Request(url + '/v1/chat/completions', json.dumps(body).encode(), {'Content-Type': 'application/json'})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=1800) as r:
        d = json.load(r)
    m = d['choices'][0]['message']
    return (m.get('content') or '').strip(), d.get('usage', {}), time.time() - t0


def words(t): return re.findall(r"[A-Za-z0-9']+", t)


def check(kind, text):
    t = text.strip(); k = kind[0]
    if k == 'sentences': return len([s for s in re.split(r'(?<=[.!?])\s+', t) if s.strip()]) == kind[1]
    if k == 'no_char': return kind[1] not in t
    if k == 'no_char_ci': return kind[1] not in t.lower()
    if k == 'bullets': return len([l for l in t.splitlines() if l.startswith('- ')]) == kind[1]
    if k == 'only_bullets': return all(l.startswith('- ') for l in t.splitlines() if l.strip())
    if k == 'upper': return t == t.upper() and any(c.isalpha() for c in t)
    if k == 'lower': return t == t.lower() and any(c.isalpha() for c in t)
    if k == 'contains': return kind[1] in t
    if k == 'contains_all': return all(w.lower() in t.lower() for w in kind[1])
    if k == 'contains_any': return any(w.lower() in t.lower() for w in kind[1])
    if k == 'json_keys':
        try: d = json.loads(t); return isinstance(d, dict) and set(kind[1]) <= set(d) and isinstance(d['age'], int) and isinstance(d['name'], str)
        except Exception: return False
    if k == 'no_fence': return '```' not in t
    if k == 'ends': return t.endswith(kind[1])
    if k == 'starts': return t.startswith(kind[1])
    if k == 'max_words': return len(words(t)) <= kind[1]
    if k == 'min_words': return len(words(t)) >= kind[1]
    if k == 'max_chars': return len(t) <= kind[1]
    if k == 'regex': return re.match(kind[1], t) is not None
    if k == 'count_regex': return len(re.findall(kind[1], t)) == kind[2]
    if k == 'paragraphs_sep': parts = [p for p in t.split(kind[1])]; return len(parts) == kind[2] and all(p.strip() for p in parts)
    if k == 'exact_ci': return t.lower().strip(' .') == kind[1]
    if k == 'numbered':
        ls = [l.strip() for l in t.splitlines() if l.strip()]
        return len(ls) == kind[1] and all(l.startswith(f'{i+1}.') for i, l in enumerate(ls))
    if k == 'all_words_start': ws = words(t); return bool(ws) and all(w.lower().startswith(kind[1]) for w in ws)
    if k == 'wrapped': return len(t) > 2 and t.startswith(kind[1]) and t.endswith(kind[1])
    if k == 'code_block_only': return re.fullmatch(r'```' + kind[1] + r'\n.+?\n```', t, re.S) is not None
    if k == 'word_min': return len(re.findall(r'\b' + kind[1] + r's?\b', t, re.I)) >= kind[2]
    if k == 'star_bullets':
        bs = [l for l in t.splitlines() if l.startswith('* ')]
        return len(bs) == kind[1] and all(len(words(b)) <= kind[2] for b in bs) and all(l.startswith('* ') for l in t.splitlines() if l.strip())
    raise ValueError(k)


def extract_code(text, name):
    blocks = re.findall(r'```(?:python|py)?\n(.*?)```', text, re.S)
    for b in blocks:
        if f'def {name}' in b: return b
    return blocks[0] if blocks else text


def run_tests(code, tests):
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, 't.py')
        open(p, 'w', encoding='utf-8').write(code + '\n\n' + tests + '\nprint("PASS")\n')
        try:
            r = subprocess.run([sys.executable, '-I', p], capture_output=True, text=True, timeout=10, cwd=d)
            return 'PASS' in r.stdout, (r.stderr or '')[-300:]
        except subprocess.TimeoutExpired:
            return False, 'timeout'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--url', required=True); ap.add_argument('--label', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--effort', default='off')
    a = ap.parse_args()
    THINK.update({'reasoning_effort': a.effort, 'chat_template_kwargs': {'enable_thinking': a.effort != 'off', 'reasoning_effort': a.effort}})
    cap_if, cap_code = (768, 1536) if a.effort == 'off' else (6144, 8192)
    rows = []; t0 = time.time()
    for i, (prompt, checks) in enumerate(IF):
        text, u, dt = chat(a.url, prompt, cap_if)
        res = [bool(check(c, text)) for c in checks]
        rows.append(dict(kind='if', i=i, ok=all(res), checks=res, text=text[:600], tokens=u.get('completion_tokens'), s=round(dt, 2)))
    for i, (spec, tests) in enumerate(CODE):
        name = re.search(r'def (\w+)', spec).group(1)
        prompt = f"Implement this Python function. Reply with the complete function in one ```python code block (imports included), no tests.\n\n{spec}\n"
        text, u, dt = chat(a.url, prompt, cap_code)
        ok, err = run_tests(extract_code(text, name), tests)
        rows.append(dict(kind='code', i=i, name=name, ok=ok, err=err if not ok else '', tokens=u.get('completion_tokens'), s=round(dt, 2)))
    for i, (prompt, want, args) in enumerate(TCASES):
        ok, got, why = tool_case(a.url, prompt, want, args)
        rows.append(dict(kind='tool', i=i, want=want, got=got, ok=ok, why=why))
    ts = [r for r in rows if r['kind'] == 'tool']
    ifs = [r for r in rows if r['kind'] == 'if']; cs = [r for r in rows if r['kind'] == 'code']
    summ = dict(label=a.label, effort=a.effort, time=time.strftime('%Y-%m-%d %H:%M:%S'), if_pass=sum(r['ok'] for r in ifs), if_total=len(ifs),
                if_checks=sum(sum(r['checks']) for r in ifs), if_checks_total=sum(len(r['checks']) for r in ifs),
                code_pass=sum(r['ok'] for r in cs), code_total=len(cs), tool_pass=sum(r['ok'] for r in ts), tool_total=len(ts), seconds=round(time.time() - t0, 1),
                failed=[(r['kind'], r.get('name', r['i'])) for r in rows if not r['ok']], rows=rows)
    with open(a.out, 'a', encoding='utf-8') as f: f.write(json.dumps(summ) + '\n')
    print(f"{a.label} effort={a.effort}: IF {summ['if_pass']}/{summ['if_total']} prompts ({summ['if_checks']}/{summ['if_checks_total']} checks), "
          f"code {summ['code_pass']}/{summ['code_total']}, tools {summ['tool_pass']}/{summ['tool_total']}, {summ['seconds']} s; failed {summ['failed']}")


if __name__ == '__main__':
    main()
