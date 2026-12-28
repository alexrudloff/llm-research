"""EXP-028: 5-Domain MoE Skill-Atlas Benchmarks, Strictly Disjoint Calibration Corpora, & Venn Diagram Modularity Engine.

Pure Python + NumPy (zero MLX/PyTorch dependency):
  - 5 strictly disjoint capability domains:
      1. `math`        : 40 step-by-step math cal texts -> eval GSM8K (n=40) + MATH-500 (n=40)
      2. `code`        : 40 algorithmic Python cal texts -> eval 40 subprocess-tested Python problems (25 core + 15 hard!)
      3. `tool_use`    : 40 structured JSON tool cal texts -> eval 20 schema-verified JSON tool calls
      4. `world_facts` : 40 encyclopedia/fact cal blocks -> eval 120 held-out world facts (60 Core + 60 Long-Tail)
      5. `prose`       : 40 literary/expository prose cal essays -> eval 40 unseen prose passages (held-out PPL) + ExactCopy/MQAR
  - Exact 5-Way Expert Venn Diagram & Modular Spine + Delta Pack Decomposition (`analyze_5way_skill_atlas`,
    `compute_union_expert_sets`, `build_modular_pack_plan`).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from jepa_lm.exp024_benchmarks import build_extended_world_knowledge_suite, select_kept_experts
from jepa_lm.exp025_frontier_bench import (
    _CAL_CODING_TRACES,
    _CAL_TOOL_TRACES,
    build_python_coding_bench,
)


DOMAINS_5: tuple[str, ...] = ("math", "code", "tool_use", "world_facts", "prose")


# =============================================================================
# 1. Extra Strictly Disjoint Calibration Texts (Bringing Every Domain to 40 Texts!)
# =============================================================================


_EXTRA_CAL_CODING_20: list[str] = [
    "Implement Bellman-Ford shortest paths with negative-cycle detection.\n```python\ndef bellman_ford(n, edges, src):\n    dist = [float('inf')] * n; dist[src] = 0\n    for _ in range(n - 1):\n        changed = False\n        for u, v, w in edges:\n            if dist[u] + w < dist[v]: dist[v] = dist[u] + w; changed = True\n        if not changed: break\n    for u, v, w in edges:\n        if dist[u] + w < dist[v]: return None\n    return dist\n```",
    "Implement an iterative segment tree supporting point updates and range sum queries.\n```python\nclass SegTree:\n    def __init__(self, arr):\n        self.n = len(arr); self.t = [0] * (2 * self.n)\n        self.t[self.n:] = arr\n        for i in range(self.n - 1, 0, -1): self.t[i] = self.t[2*i] + self.t[2*i+1]\n    def update(self, i, val):\n        i += self.n; self.t[i] = val\n        while i > 1: i >>= 1; self.t[i] = self.t[2*i] + self.t[2*i+1]\n    def query(self, l, r):\n        res = 0; l += self.n; r += self.n\n        while l < r:\n            if l & 1: res += self.t[l]; l += 1\n            if r & 1: r -= 1; res += self.t[r]\n            l >>= 1; r >>= 1\n        return res\n```",
    "Implement Tarjan's bridge-finding algorithm on an undirected graph.\n```python\ndef find_bridges(n, edges):\n    adj = [[] for _ in range(n)]\n    for u, v in edges: adj[u].append(v); adj[v].append(u)\n    disc, low, bridges, t = [-1]*n, [0]*n, [], [0]\n    def dfs(u, p):\n        disc[u] = low[u] = t[0]; t[0] += 1\n        for v in adj[u]:\n            if v == p: continue\n            if disc[v] == -1:\n                dfs(v, u); low[u] = min(low[u], low[v])\n                if low[v] > disc[u]: bridges.append((u, v))\n            else: low[u] = min(low[u], disc[v])\n    for i in range(n):\n        if disc[i] == -1: dfs(i, -1)\n    return bridges\n```",
    "Implement a token-bucket rate limiter class.\n```python\nclass TokenBucket:\n    def __init__(self, rate, capacity):\n        self.rate = rate; self.cap = capacity; self.tokens = float(capacity); self.last = 0.0\n    def allow(self, now, cost=1.0):\n        self.tokens = min(self.cap, self.tokens + (now - self.last) * self.rate)\n        self.last = now\n        if self.tokens >= cost: self.tokens -= cost; return True\n        return False\n```",
    "Implement Rabin-Karp rolling hash substring search.\n```python\ndef rabin_karp(text, pat):\n    n, m = len(text), len(pat)\n    if m == 0 or m > n: return []\n    base, mod = 257, 10**9 + 7\n    hp = ht = 0; power = pow(base, m - 1, mod)\n    for i in range(m): hp = (hp * base + ord(pat[i])) % mod; ht = (ht * base + ord(text[i])) % mod\n    hits = []\n    for i in range(n - m + 1):\n        if hp == ht and text[i:i+m] == pat: hits.append(i)\n        if i + m < n: ht = ((ht - ord(text[i]) * power) * base + ord(text[i+m])) % mod\n    return hits\n```",
    "Implement a Bloom filter using multiple salted SHA-256 bit probes.\n```python\nimport hashlib\nclass BloomFilter:\n    def __init__(self, bits=1024, hashes=4): self.m = bits; self.k = hashes; self.arr = bytearray((bits+7)//8)\n    def _pos(self, key):\n        b = key.encode()\n        for i in range(self.k):\n            h = int.from_bytes(hashlib.sha256(b + bytes([i])).digest()[:4], 'big')\n            yield h % self.m\n    def add(self, key):\n        for p in self._pos(key): self.arr[p >> 3] |= 1 << (p & 7)\n    def maybe_contains(self, key): return all(self.arr[p >> 3] & (1 << (p & 7)) for p in self._pos(key))\n```",
    "Implement consistent hashing ring with virtual nodes.\n```python\nimport bisect, hashlib\nclass HashRing:\n    def __init__(self, replicas=64): self.rep = replicas; self.ring = []; self.map = {}\n    def _h(self, s): return int(hashlib.md5(s.encode()).hexdigest(), 16)\n    def add_node(self, node):\n        for i in range(self.rep):\n            k = self._h(f'{node}:{i}'); bisect.insort(self.ring, k); self.map[k] = node\n    def get_node(self, key):\n        if not self.ring: return None\n        idx = bisect.bisect(self.ring, self._h(key)) % len(self.ring)\n        return self.map[self.ring[idx]]\n```",
    "Implement iterative quicksort with median-of-three pivot selection.\n```python\ndef quicksort(a):\n    a = list(a); st = [(0, len(a) - 1)]\n    while st:\n        lo, hi = st.pop()\n        if lo >= hi: continue\n        piv = a[(lo + hi) // 2]; i, j = lo, hi\n        while i <= j:\n            while a[i] < piv: i += 1\n            while a[j] > piv: j -= 1\n            if i <= j: a[i], a[j] = a[j], a[i]; i += 1; j -= 1\n        if lo < j: st.append((lo, j))\n        if i < hi: st.append((i, hi))\n    return a\n```",
    "Implement Edmonds-Karp maximum flow on a directed capacity graph.\n```python\nfrom collections import deque, defaultdict\ndef max_flow(edges, s, t):\n    cap = defaultdict(lambda: defaultdict(int))\n    for u, v, c in edges: cap[u][v] += c\n    flow = 0\n    while True:\n        par = {s: None}; q = deque([s])\n        while q and t not in par:\n            u = q.popleft()\n            for v, c in cap[u].items():\n                if v not in par and c > 0: par[v] = u; q.append(v)\n        if t not in par: break\n        aug = float('inf'); v = t\n        while v != s: u = par[v]; aug = min(aug, cap[u][v]); v = u\n        v = t\n        while v != s: u = par[v]; cap[u][v] -= aug; cap[v][u] += aug; v = u\n        flow += aug\n    return flow\n```",
    "Implement a CSV line parser handling quoted fields and escaped double quotes.\n```python\ndef parse_csv_line(line):\n    fields, cur, in_q, i = [], [], False, 0\n    while i < len(line):\n        ch = line[i]\n        if in_q:\n            if ch == '\"' and i + 1 < len(line) and line[i+1] == '\"': cur.append('\"'); i += 1\n            elif ch == '\"': in_q = False\n            else: cur.append(ch)\n        else:\n            if ch == '\"': in_q = True\n            elif ch == ',': fields.append(''.join(cur)); cur = []\n            else: cur.append(ch)\n        i += 1\n    fields.append(''.join(cur)); return fields\n```",
    "Implement a sparse table for O(1) static range minimum queries.\n```python\nclass SparseTableRMQ:\n    def __init__(self, arr):\n        n = len(arr); k = n.bit_length(); self.st = [list(arr)]\n        for j in range(1, k):\n            prev = self.st[-1]; span = 1 << (j - 1)\n            self.st.append([min(prev[i], prev[i+span]) for i in range(n - (1 << j) + 1)])\n    def query(self, l, r):\n        j = (r - l + 1).bit_length() - 1\n        return min(self.st[j][l], self.st[j][r - (1 << j) + 1])\n```",
    "Implement Manacher's algorithm computing palindrome radii in linear time.\n```python\ndef manacher_radii(s):\n    t = '#' + '#'.join(s) + '#'\n    p = [0] * len(t); c = r = 0\n    for i in range(len(t)):\n        mir = 2 * c - i\n        if i < r: p[i] = min(r - i, p[mir])\n        while i - p[i] - 1 >= 0 and i + p[i] + 1 < len(t) and t[i-p[i]-1] == t[i+p[i]+1]: p[i] += 1\n        if i + p[i] > r: c, r = i, i + p[i]\n    return p\n```",
    "Implement a binary heap supporting decrease-key via index map.\n```python\nclass IndexedMinHeap:\n    def __init__(self): self.h = []; self.pos = {}\n    def _swap(self, i, j):\n        self.h[i], self.h[j] = self.h[j], self.h[i]\n        self.pos[self.h[i][1]] = i; self.pos[self.h[j][1]] = j\n    def push_or_decrease(self, key, prio):\n        if key in self.pos:\n            i = self.pos[key]\n            if prio >= self.h[i][0]: return\n            self.h[i] = (prio, key)\n        else:\n            i = len(self.h); self.h.append((prio, key)); self.pos[key] = i\n        while i > 0 and self.h[(i-1)//2][0] > self.h[i][0]: self._swap(i, (i-1)//2); i = (i-1)//2\n```",
    "Implement Floyd-Warshall all-pairs shortest paths.\n```python\ndef floyd_warshall(mat):\n    n = len(mat); d = [row[:] for row in mat]\n    for k in range(n):\n        for i in range(n):\n            for j in range(n):\n                if d[i][k] + d[k][j] < d[i][j]: d[i][j] = d[i][k] + d[k][j]\n    return d\n```",
    "Implement Z-algorithm string prefix-match array in O(n).\n```python\ndef z_array(s):\n    n = len(s); z = [0] * n; l = r = 0\n    for i in range(1, n):\n        if i < r: z[i] = min(r - i, z[i - l])\n        while i + z[i] < n and s[z[i]] == s[i + z[i]]: z[i] += 1\n        if i + z[i] > r: l, r = i, i + z[i]\n    return z\n```",
    "Implement reservoir sampling selecting k uniform items from a stream.\n```python\nimport random\ndef reservoir_sample(stream, k, seed=0):\n    rng = random.Random(seed); res = []\n    for i, item in enumerate(stream):\n        if i < k: res.append(item)\n        else:\n            j = rng.randint(0, i)\n            if j < k: res[j] = item\n    return res\n```",
    "Implement Huffman coding tree builder returning canonical code lengths.\n```python\nimport heapq\ndef huffman_codes(freqs):\n    pq = [[w, [[sym, '']]] for sym, w in freqs.items()]\n    heapq.heapify(pq)\n    while len(pq) > 1:\n        lo, hi = heapq.heappop(pq), heapq.heappop(pq)\n        for p in lo[1]: p[1] = '0' + p[1]\n        for p in hi[1]: p[1] = '1' + p[1]\n        heapq.heappush(pq, [lo[0] + hi[0], lo[1] + hi[1]])\n    return dict(pq[0][1]) if pq else {}\n```",
    "Implement a doubly-linked list supporting O(1) move-to-front and tail eviction.\n```python\nclass Node:\n    def __init__(self, k=None, v=None): self.k, self.v, self.prev, self.next = k, v, None, None\nclass DLL:\n    def __init__(self): self.h, self.t = Node(), Node(); self.h.next = self.t; self.t.prev = self.h\n    def remove(self, n): n.prev.next, n.next.prev = n.next, n.prev\n    def push_front(self, n): n.next, n.prev = self.h.next, self.h; self.h.next.prev = n; self.h.next = n\n```",
    "Implement binary lifting lowest common ancestor (LCA) preprocessing on a rooted tree.\n```python\ndef build_lca(parent, depth):\n    n = len(parent); lg = max(1, n.bit_length())\n    up = [parent[:]] + [[-1]*n for _ in range(lg - 1)]\n    for j in range(1, lg):\n        for i in range(n):\n            p = up[j-1][i]; up[j][i] = up[j-1][p] if p != -1 else -1\n    return up\n```",
    "Implement deterministic Miller-Rabin primality test for 64-bit integers.\n```python\ndef is_prime_mr(n):\n    if n < 2: return False\n    for p in (2,3,5,7,11,13,17,19,23,29,31,37):\n        if n == p: return True\n        if n % p == 0: return False\n    d, s = n - 1, 0\n    while d % 2 == 0: d //= 2; s += 1\n    for a in (2,3,5,7,11,13,17):\n        x = pow(a, d, n)\n        if x in (1, n - 1): continue\n        for _ in range(s - 1):\n            x = pow(x, 2, n)\n            if x == n - 1: break\n        else: return False\n    return True\n```",
]

_EXTRA_CAL_TOOL_25: list[str] = [
    'User: Rotate TLS certificate cert-prod-7 with auto-reload enabled.\nAssistant: {"tool": "rotate_cert", "arguments": {"cert_id": "cert-prod-7", "auto_reload": true}}',
    'User: Export analytics table daily_revenue as parquet to s3://data-lake/exports/rev.parquet.\nAssistant: {"tool": "export_table", "arguments": {"table": "daily_revenue", "format": "parquet", "destination": "s3://data-lake/exports/rev.parquet"}}',
    'User: Grant read-only role to user sam@acme.io on project telemetry-v2.\nAssistant: {"tool": "grant_iam_role", "arguments": {"principal": "sam@acme.io", "role": "viewer", "project": "telemetry-v2"}}',
    'User: Pause cron job nightly-vacuum in environment staging for 24 hours.\nAssistant: {"tool": "pause_job", "arguments": {"job_name": "nightly-vacuum", "env": "staging", "hours": 24}}',
    'User: Open a GitHub issue in repo core/engine titled Memory leak in tokenizer with label bug.\nAssistant: {"tool": "create_issue", "arguments": {"repo": "core/engine", "title": "Memory leak in tokenizer", "labels": ["bug"]}}',
    'User: Trigger Canary deploy of build v4.12.3 at 10 percent traffic.\nAssistant: {"tool": "start_canary", "arguments": {"version": "v4.12.3", "traffic_percent": 10}}',
    'User: Fetch weather forecast for Tokyo for the next 5 days in Celsius.\nAssistant: {"tool": "get_weather", "arguments": {"city": "Tokyo", "days": 5, "units": "celsius"}}',
    'User: Translate the phrase Good morning everyone into Spanish formally.\nAssistant: {"tool": "translate_text", "arguments": {"text": "Good morning everyone", "target_lang": "es", "tone": "formal"}}',
    'User: Refund charge ch_99412 for 42.75 USD due to duplicate billing.\nAssistant: {"tool": "issue_refund", "arguments": {"charge_id": "ch_99412", "amount": 42.75, "currency": "USD", "reason": "duplicate"}}',
    'User: Snapshot RDS instance prod-pg-1 with identifier pre-mig-2026.\nAssistant: {"tool": "create_db_snapshot", "arguments": {"instance_id": "prod-pg-1", "snapshot_id": "pre-mig-2026"}}',
    'User: List open pull requests authored by maya in repo web/dashboard.\nAssistant: {"tool": "list_prs", "arguments": {"repo": "web/dashboard", "author": "maya", "state": "open"}}',
    'User: Purge CDN cache for path /assets/v3/* across all edge pops.\nAssistant: {"tool": "purge_cdn", "arguments": {"path_pattern": "/assets/v3/*", "global": true}}',
    'User: Create feature flag fast_checkout enabled for 25 percent of beta users.\nAssistant: {"tool": "set_feature_flag", "arguments": {"flag": "fast_checkout", "segment": "beta", "rollout_pct": 25}}',
    'User: Download artifact build_884.zip from pipeline ci-main to ./dist.\nAssistant: {"tool": "download_artifact", "arguments": {"pipeline": "ci-main", "artifact": "build_884.zip", "dest_dir": "./dist"}}',
    'User: Send email to ops@acme.io with subject Failover complete and high priority.\nAssistant: {"tool": "send_email", "arguments": {"to": "ops@acme.io", "subject": "Failover complete", "priority": "high"}}',
    'User: Reserve 2 conference rooms on Floor 4 for Friday 14:00 to 16:00.\nAssistant: {"tool": "book_room", "arguments": {"floor": 4, "count": 2, "day": "Friday", "start": "14:00", "end": "16:00"}}',
    'User: Run security vulnerability scan on container image registry/api:2.9.\nAssistant: {"tool": "scan_image", "arguments": {"image": "registry/api:2.9", "severity_threshold": "medium"}}',
    'User: Add DNS A record api2.example.com pointing to 203.0.113.42 with TTL 300.\nAssistant: {"tool": "upsert_dns", "arguments": {"type": "A", "host": "api2.example.com", "value": "203.0.113.42", "ttl": 300}}',
    'User: Archive S3 bucket old-logs-2024 into Glacier Deep Archive storage class.\nAssistant: {"tool": "set_storage_tier", "arguments": {"bucket": "old-logs-2024", "tier": "GLACIER_DEEP_ARCHIVE"}}',
    'User: Inspect Kafka consumer lag for group billing-sync on topic payments.\nAssistant: {"tool": "kafka_consumer_lag", "arguments": {"group": "billing-sync", "topic": "payments"}}',
    'User: Cancel subscription sub_5501 at the end of the current billing period.\nAssistant: {"tool": "cancel_subscription", "arguments": {"subscription_id": "sub_5501", "at_period_end": true}}',
    'User: Create Redis cluster cache-west with 3 shards and engine version 7.2.\nAssistant: {"tool": "create_redis", "arguments": {"name": "cache-west", "shards": 3, "version": "7.2"}}',
    'User: Verify webhook signature header X-Sig for payload_id ev_3109.\nAssistant: {"tool": "verify_webhook", "arguments": {"header": "X-Sig", "event_id": "ev_3109"}}',
    'User: Tag Docker image ml-worker:latest as ml-worker:release-18.\nAssistant: {"tool": "tag_image", "arguments": {"source": "ml-worker:latest", "target": "ml-worker:release-18"}}',
    'User: Lock repository branch release-2.0 to require 2 approving reviews.\nAssistant: {"tool": "protect_branch", "arguments": {"branch": "release-2.0", "required_approvals": 2}}',
]

_PROSE_CAL_40: list[str] = [
    "Harbor pilots learn to read water the way mountaineers read snow. Beneath an apparently calm inlet, opposing tides slide past one another in quiet ribbons, tugging a hull sideways long before a gust touches the sails. Experienced captains judge a channel not by its painted buoys alone, but by the tilt of kelp beds and the faint feathered ripple where shoals rise near the surface.",
    "For centuries, clockmakers fought temperature as fiercely as friction. A brass pendulum expands slightly on warm summer afternoons, slowing its swing by just enough seconds each day to derail celestial navigation. Compensating gridiron pendulums paired alternating rods of brass and steel so that one metal's downward expansion lifted the bob back to its exact center of oscillation.",
    "Old libraries smell faintly of vanilla and dry almonds because aging paper releases trace aromatic aldehydes as lignin breaks down over decades. Conservators monitor humidity and light exposure closely, yet many readers still treasure the tactile warmth of stitched cotton rag volumes that open flat without creaking.",
    "Migratory songbirds cross open seas at night, steering by an internal compass calibrated against both the rotating dome of stars and the inclination of Earth's magnetic field. When coastal storm clouds obscure the horizon, flocks descend along barrier islands to rest and rebuild fat reserves before resuming their northward journey.",
    "Public squares thrive when their edges invite lingering rather than hurried transit. Deep stone arcades, movable cafe chairs, and shaded benches allow strangers to share space comfortably without forcing conversation, turning an ordinary crossroads into the informal living room of a neighborhood.",
    "Glassblowers work in a rhythm dictated by cooling viscosity rather than the wall clock. Pulled from the glory hole at bright orange heat, molten silica behaves like thick honey, drooping unless turned continuously on the blowpipe; ten seconds later it stiffens into an unyielding shell that must be reheated before another breath can shape it.",
    "Alpine meadows bloom in a compressed sprint as soon as spring meltwater clears the gravel slopes. Low cushion plants trap daytime warmth close to the ground, shielding delicate buds from freezing night winds while attracting bumblebees that vibrate cold anthers to shake loose pollen.",
    "Acoustic designers of concert halls balance clarity against enveloping warmth. If sound reflections arrive too late, rapid string passages smear into mud; if the hall absorbs too much energy, cellos sound thin and remote. Timber balconies and irregular plaster coffers scatter waves evenly toward every tier of seats.",
    "Dry-stone walls endure centuries of frost heave precisely because they contain no mortar. Each flat fieldstone rests across two stones beneath it, allowing rainwater to drain freely while tiny shifts settle the structure tighter under gravity rather than cracking it apart.",
    "Typography shapes trust before a reader consciously processes a single claim. Generous line spacing, balanced margins, and crisp serifs reduce visual fatigue during long essays, whereas cramped columns force the eye to backtrack repeatedly along the wrong line.",
    "Coastal fog forests harvest moisture directly from drifting marine clouds. Long needles comb microscopic droplets out of the air until water drips steadily onto ferns below, sustaining cool mossy groves even during months without measurable rainfall.",
    "Bookbinders once marbled endpapers by floating mineral pigments on a thickened bath of carrageenan moss. Drawing a fine brass comb across the surface stretched droplets into feathered plumes, and laying a damp sheet briefly onto the bath lifted a one-of-a-kind pattern that could never be duplicated exactly.",
    "River deltas rearrange themselves constantly as sediment settles wherever currents slacken. Sandbars emerge after spring floods, catch drifting willow seeds, and gradually anchor new islands while older channels silt shut and bend away toward the sea.",
    "Sourdough bakers treat fermentation as a quiet negotiation with wild yeast and lactic bacteria. Cool overnight retarding slows gas production while allowing enzymes to unlock subtle wheat aromas, yielding an open crumb and blistered mahogany crust.",
    "Observatory domes are painted reflective white and ventilated through wide louvers so daytime heat never lingers inside the chamber. Even a slight plume of warm air rising past the mirror distorts distant starlight into trembling blurs.",
    "Traditional Japanese joinery fastens heavy timber beams without iron nails by carving interlocking mortises and wedges. Because wood swells in humid summers and shrinks in dry winters, tight wooden pegs flex naturally with the seasons rather than rusting or splitting the grain.",
    "Desert tortoises spend most of the scorching season tucked inside deep earthen burrows where temperatures stay remarkably steady. When sudden summer monsoons soak the hardpan, they emerge to drink from shallow puddles and graze on tender desert annuals.",
    "Cartographers of the nineteenth century engraved hachures—thousands of hair-thin directional strokes—onto copper plates to convey steepness and ridgelines. Stepping back from a finished sheet, the eye perceived sculpted mountains rising straight off flat rag paper.",
    "Violin makers tap seasoned spruce plates lightly near their ears, listening for clean ringing tap tones as they shave fractions of a millimeter from the interior arch. Too stiff a top chokes quiet notes; too thin a plate loses projection across a crowded hall.",
    "Coral reefs behave like bustling vertical cities built from sunlit limestone skeletons. Parrotfish graze algae off the rock and excrete fine white sand, while cleaner wrasses run busy grooming stations where larger reef predators wait patiently in line.",
    "Steam locomotives demanded constant choreography between engineer and fireman. Throwing coal evenly across the grate maintained boiler pressure on long mountain grades without suffocating the draft, while careful sanding prevented steel driving wheels from slipping on wet autumn leaves.",
    "Botanical illustrators blend scientific discipline with quiet artistry, dissecting flowers under magnifiers to record exact petal venation, seed pods, and root structures that photographs often hide in shadow.",
    "Urban bike corridors work best when protected by physical curbs rather than painted stripes alone. When families and older commuters feel genuinely safe from turning trucks, ridership climbs rapidly and neighborhood shops notice livelier foot traffic.",
    "Salt marshes act as living shock absorbers along storm-prone coastlines. Dense cordgrass stems slow incoming surges and trap suspended silt, gradually building elevation even as tides rise and fall twice each day.",
    "Handwoven wool rugs derive their depth of color from tiny natural variations in dye vats, a shifting sheen weavers call abrash. Rather than looking flawed, those subtle horizontal bands give woven wool a warmth that flat synthetic yarns rarely imitate.",
    "Lighthouse Fresnel lenses revolutionized maritime safety by folding bulky glass into concentric stepped prisms. Capturing stray light above and below the lamp flame, a single oil wick could suddenly project a crisp beam twenty miles across dark swells.",
    "Highland shepherds once relied on whistled commands carrying cleanly across windy valleys where spoken voices vanished. Well-trained border collies read both pitch and pacing, flanking wide around nervous ewes without scattering the flock.",
    "Fresco painters worked against the drying speed of wet lime plaster, completing only one day's patch—a giornata—before evening. As calcium hydroxide absorbed carbon dioxide from the air, pigments locked chemically inside the stone surface itself.",
    "Night markets come alive just as office towers darken, filling narrow lanes with glowing lanterns, sizzling woks, and rapid bargaining. The best stalls specialize in one perfected dish handed down over decades rather than sprawling menus.",
    "Glacial moraines preserve silent records of ancient ice ages in ridges of unsorted boulders and gravel. Geologists trace those stony arcs across valleys to reconstruct how far vanished ice sheets once advanced before retreating uphill.",
    "Documentary filmmakers spend far more hours listening than filming. When subjects grow comfortable enough to forget the lens, small pauses and unscripted gestures often carry deeper emotional truth than any rehearsed interview answer.",
    "Orchard growers prune dormant apple trees in late winter to open the canopy to summer sunlight and brisk air. Removing crowded inward branches trades raw sprout quantity for healthier fruit that ripens evenly without fungal blight.",
    "Porcelain kilns demand delicate atmospheric control near peak firing temperatures. Restricting oxygen during reduction pulls trace iron inside the glaze toward cool celadon greens, whereas an oxidizing draft warms the same clay into ivory and honey tones.",
    "Tidal pools mirror miniature oceans left behind twice daily between basalt rocks. Barnacles seal their calcareous plates tight against noon sun, while anemones retract their tentacles into glistening jelly domes until cool surf returns.",
    "Bridge engineers design expansion joints with interlocking steel teeth so long spans can lengthen inches during July heatwaves and contract during January freezes without buckling concrete piers.",
    "Oral storytellers adjust cadence, gesture, and suspense to the breathing of the room around them. Unlike printed novels frozen on a page, living tales subtly evolve with each generation while keeping their emotional spine intact.",
    "Peat bogs preserve ancient wooden trackways and pollen grains for millennia because acidic, oxygen-poor water slows bacterial decay almost to a halt. Paleobotanists core those dark layers like pages of a buried climate diary.",
    "Espresso extraction rewards tiny adjustments in grind uniformity and water temperature. Channeled puck fractures rush water through weak spots, yielding sour yet bitter cups, whereas an even tamp produces syrupy sweetness and hazelnut crema.",
    "Mountain railways cling to cliffs through spiral tunnels carved directly inside solid granite, trading steep direct climbs for gentle curved grades that steel wheels can grip reliably in snow.",
    "Restoring a historic theater requires reconciling modern safety codes with century-old plaster acoustics and gilded prosceniums. Invisible ventilation channels tucked behind ornate grilles keep audiences comfortable without muting the room's original resonance.",
]

_PROSE_EVAL_40: list[str] = [
    "Autumn arrives slowly in valley vineyards, turning hillside rows from dusty olive into ribbons of ochre and crimson. Growers walk between trellises before dawn, tasting skins and checking seeds rather than trusting sugar readings alone, because crisp night air preserves bright acidity long after warm afternoons ripen the fruit.",
    "Sailing ships once carried barrels of sand and holystones to scrub oak decks white every morning. Beyond keeping planks clean and watertight, the steady daily routine fought cabin restlessness during long doldrum crossings when the sails hung motionless beneath tropical skies.",
    "Old stone bridges survive floods partly because cutwaters—pointed masonry prows facing upstream—split rushing debris and direct turbulent eddies smoothly past the piers. Where engineers neglected scour protection underneath, swift currents quietly undermined foundations from below.",
    "Beekeepers judge a hive's vitality by sound before lifting a single wooden frame. A steady, low hum signals a calm colony busy curing nectar, whereas a sharp restless roar warns of missing royalty or an approaching summer swarm.",
    "Subway maps succeed by deliberately bending geography into clean horizontal, vertical, and forty-five-degree lines. Commuters rarely care whether two downtown stations sit three hundred yards apart above ground; they care which transfer platform spares them stairs and wasted minutes.",
    "Cedar canoes feel surprisingly lively underfoot because thin bent ribs flex slightly against choppy lake waves instead of slamming rigidly across them. Painted canvas stretched tight over the planking seals out cold water while keeping the hull light enough for one paddler to portage.",
    "Botanical gardens built grand iron-and-glass conservatories in the nineteenth century to shelter tropical palms through northern winters. Curved wrought-iron ribs allowed slender glazing bars that admitted precious winter sun without collapsing under heavy February snow.",
    "Volcanic soils rank among Earth's most fertile farmlands once centuries of weathering break dark basalt into mineral-rich loam. Farmers return to terraced slopes again and again despite distant rumblings because harvests there outperform neighboring plains.",
    "Watchmakers working under bright loupes rest their forearms lightly against raised workbench edges so tiny tweezers never tremble while setting ruby jewels into brass bridges. A dropped balance spring thinner than an eyelash can vanish completely into floorboards.",
    "Desert canyons sculpt dramatic slot corridors not from steady rivers, but from rare violent flash floods carrying abrasive sand and cobbles. In minutes, swirling silt scours smooth sandstone waves that glow amber under shafts of midday sunlight.",
    "Printmakers carving linoleum blocks learn to think in reverse, cutting away every line meant to remain blank paper while sparing raised ridges that will catch sticky ink. Pulling the first damp proof from the press reveals surprises no pencil sketch predicted.",
    "Estuaries serve as vital nurseries for ocean fisheries because brackish shallows shelter juvenile shrimp and flounder from larger open-water predators while delivering steady nutrients washed downstream from inland watersheds.",
    "Quiet reading rooms encourage sustained thought through subtle architectural cues: tall north-facing windows that avoid harsh glare, heavy oak tables that discourage fidgeting, and warm desk lamps carving personal islands of focus across a shared hall.",
    "Snowshoes distribute a hiker's weight across broad ash frames laced with rawhide or modern decking so each step compacts loose powder instead of plunging waist-deep into drifts. Breaking trail uphill remains exhausting work, so experienced groups rotate the lead every few minutes.",
    "Pipe organs fill cathedrals with sound by channeling pressurized wind through hundreds of tuned metal and wooden pipes grouped into distinct tonal ranks. Pulling different stops lets one player evoke flutes, trumpets, or trembling strings across vast stone vaults.",
    "Prairie wildfires once renewed native grasslands every few years, clearing encroaching shrubs and returning blackened litter to dark soil. Deep fibrous grass roots survived untouched beneath the ash and sent bright green shoots upward after the first rain.",
    "Ceramicists wedge damp clay in a spiraling ram's-head motion to expel trapped air bubbles and align microscopic platelets evenly before throwing on the wheel. Unwedged pockets expand violently in the kiln, cracking weeks of careful shaping.",
    "Early mapmakers decorated uncharted oceans with sea serpents and compass roses partly to fill empty parchment and partly to acknowledge the genuine edge of human knowledge. Every returning voyage slowly pushed those mythical borders further outward.",
    "Timber framers raise heavy barn bents together in coordinated pulls using ropes, pike poles, and shouted timing cues. Once pegged into place, triangular knee braces stiffen the skeleton against decades of winter gales.",
    "Kelp forests sway underwater like sunlit cathedrals off cold rocky coasts, anchored to seafloor boulders by tangled holdfasts rather than true roots. Sea otters wrap themselves in floating fronds before sleeping so gentle currents do not drift them out to sea.",
    "Film editors shape narrative tension as much through silence and pacing as through dialogue. Cutting half a second earlier on a character's glance can turn polite conversation into quiet suspicion without adding a single spoken word.",
    "Terraced rice paddies carved across steep mountain ridges turn fragile hillsides into stepped mirror ponds that hold monsoon rains gently in place. Shared irrigation gates require upstream and downstream villages to coordinate planting schedules closely.",
    "Brass instruments gain expressive warmth from the player's breath support and subtle lip tension rather than mechanical keys alone. Even small shifts in embouchure bend pitch smoothly or brighten a quiet note into a ringing fanfare.",
    "Cider makers blend tart crabapples, bittersweet heritage fruit, and aromatic dessert varieties the way winemakers balance grape lots. Single sweet supermarket apples ferment thin and flat without tannins and bright malic bite to anchor the finish.",
    "Suspension bridges earn their graceful silhouettes from cables hanging in natural curves that channel roadway loads cleanly back to massive concrete anchorages. Aerodynamic box decks keep crosswinds from setting off dangerous rhythmic twisting.",
    "Monastery scriptoria preserved fragile classical texts across turbulent centuries through painstaking parchment copying by quill and iron-gall ink. Marginal glosses added by later scholars often reveal how each era reinterpreted inherited ideas.",
    "Monsoon winds reverse direction twice yearly as continental landmasses heat and cool faster than surrounding tropical seas. Historic merchant fleets timed entire voyages across the Indian Ocean around those dependable seasonal shifts.",
    "Truffle hunters walk oak woodlands at dawn alongside trained dogs whose noses detect faint aromatic compounds underground. Digging carefully with narrow spades and refilling each hollow protects delicate root fungi for future seasons.",
    "Historic canal locks lift heavy cargo barges over rolling hills using nothing more than gravity and tightly fitted timber gates. Opening lower sluice paddles drains a chamber calmly in minutes while boats settle gently onto the lower level.",
    "Snowy owls hunt silently over open tundra thanks to velvety wing fringes that break up turbulent airflow during swoops. Unlike woodland owls active strictly after dusk, Arctic summers train them to stalk voles in broad pale daylight.",
    "Luthier workshops smell sharply of hide glue, shaved maple, and spirit varnish drying in sunlit cabinets. Finishing coats go on in whisper-thin layers over weeks so the wooden box vibrates freely without becoming brittle.",
    "Mountain refuges built along high ridge passes rely on solar panels, rainwater cisterns, and helicopter supply drops each spring. Travelers arriving soaked and tired find hot soup, wool blankets, and shared trail advice around long pine tables.",
    "Stained-glass artisans paint fine facial details onto colored glass with dark vitreous enamel before firing pieces in a kiln to fuse pigment permanently into the surface. Lead cames then weave separate panes into luminous narrative windows.",
    "Sand dunes migrate slowly downwind grain by grain as gusts bounce quartz particles up the gentle windward slope until they cascade down the steeper slip face. Over decades, advancing ridges can swallow abandoned roads and palm groves alike.",
    "Local farmers' markets reconnect city cooks to short seasonal harvests that long-haul supermarkets rarely stock: fragile figs, heirloom tomatoes, and spicy spring greens picked before sunrise that morning.",
    "Bells cast in bronze alloys cool slowly inside buried clay molds for days before founders chip away the loam to test their strike note. Careful lathe tuning along inner sound bows aligns harmonic overtones into a clear lingering hum.",
    "Migrating salmon locate their home tributary years after swimming to open ocean by recognizing faint chemical signatures dissolved in native river water. Leaping waterfalls exhausts their energy reserves completely as they push upstream to gravel spawning beds.",
    "Old cobblestone streets slow neighborhood traffic naturally without signs or cameras because uneven granite sets vibrate tires loudly above modest speeds while allowing rainwater to seep straight into subsoil.",
    "Plein-air painters pack compact pochade boxes and work rapidly outdoors before shifting afternoon clouds transform shadow colors across a hillside. Capturing fleeting light teaches bolder brushwork than copying static studio snapshots.",
    "Public transit reliability matters even more to riders than peak top speed. When trains arrive cleanly every four minutes without consulting a timetable, commuters stop planning trips around schedules and treat the network like a moving sidewalk.",
]


# =============================================================================
# 2. 15 Harder Algorithmic Python Eval Problems (Combined Total = 40 Exec Python!)
# =============================================================================


_HARD_PYTHON_CODING_15: list[dict[str, str]] = [
    {
        "id": "code_26_regex_match",
        "prompt": "Write a Python function `is_regex_match(s: str, p: str) -> bool` implementing full-string regular expression matching supporting `.` (any single char) and `*` (zero or more of preceding element).",
        "reference": "def is_regex_match(s, p):\n    m, n = len(s), len(p)\n    dp = [[False]*(n+1) for _ in range(m+1)]\n    dp[0][0] = True\n    for j in range(2, n+1):\n        if p[j-1] == '*': dp[0][j] = dp[0][j-2]\n    for i in range(1, m+1):\n        for j in range(1, n+1):\n            if p[j-1] == '*':\n                dp[i][j] = dp[i][j-2] or (dp[i-1][j] and p[j-2] in (s[i-1], '.'))\n            elif p[j-1] in (s[i-1], '.'):\n                dp[i][j] = dp[i-1][j-1]\n    return dp[m][n]\n",
        "tests": "assert is_regex_match('aa', 'a') is False\nassert is_regex_match('aa', 'a*') is True\nassert is_regex_match('ab', '.*') is True\nassert is_regex_match('aab', 'c*a*b') is True\nassert is_regex_match('mississippi', 'mis*is*p*.') is False\n",
    },
    {
        "id": "code_27_largest_rect_hist",
        "prompt": "Write a Python function `largest_rectangle(heights: list[int]) -> int` returning the area of the largest rectangle in a histogram in O(n) time.",
        "reference": "def largest_rectangle(heights):\n    st, best = [], 0\n    for i, h in enumerate(heights + [0]):\n        while st and heights[st[-1]] > h:\n            H = heights[st.pop()]\n            W = i if not st else i - st[-1] - 1\n            best = max(best, H * W)\n        st.append(i)\n    return best\n",
        "tests": "assert largest_rectangle([2,1,5,6,2,3]) == 10\nassert largest_rectangle([2,4]) == 4\nassert largest_rectangle([6,2,5,4,5,1,6]) == 12\nassert largest_rectangle([]) == 0\n",
    },
    {
        "id": "code_28_word_ladder",
        "prompt": "Write a Python function `word_ladder_len(begin: str, end: str, word_list: list[str]) -> int` returning the number of words in the shortest single-letter transformation sequence from `begin` to `end` (0 if impossible).",
        "reference": "from collections import deque\ndef word_ladder_len(begin, end, word_list):\n    ws = set(word_list)\n    if end not in ws: return 0\n    q = deque([(begin, 1)]); seen = {begin}\n    while q:\n        w, d = q.popleft()\n        if w == end: return d\n        for i in range(len(w)):\n            for ch in 'abcdefghijklmnopqrstuvwxyz':\n                nw = w[:i] + ch + w[i+1:]\n                if nw in ws and nw not in seen: seen.add(nw); q.append((nw, d+1))\n    return 0\n",
        "tests": "assert word_ladder_len('hit', 'cog', ['hot','dot','dog','lot','log','cog']) == 5\nassert word_ladder_len('hit', 'cog', ['hot','dot','dog','lot','log']) == 0\nassert word_ladder_len('a', 'c', ['a','b','c']) == 2\n",
    },
    {
        "id": "code_29_n_queens_count",
        "prompt": "Write a Python function `count_n_queens(n: int) -> int` returning the number of distinct valid placements of `n` non-attacking queens on an `n x n` chessboard.",
        "reference": "def count_n_queens(n):\n    cols, d1, d2 = set(), set(), set()\n    def dfs(r):\n        if r == n: return 1\n        tot = 0\n        for c in range(n):\n            if c in cols or (r-c) in d1 or (r+c) in d2: continue\n            cols.add(c); d1.add(r-c); d2.add(r+c)\n            tot += dfs(r+1)\n            cols.remove(c); d1.remove(r-c); d2.remove(r+c)\n        return tot\n    return dfs(0)\n",
        "tests": "assert count_n_queens(1) == 1\nassert count_n_queens(4) == 2\nassert count_n_queens(5) == 10\nassert count_n_queens(8) == 92\n",
    },
    {
        "id": "code_30_burst_balloons",
        "prompt": "Write a Python function `max_balloon_coins(nums: list[int]) -> int` returning the maximum coins collected by bursting all balloons (bursting `i` yields `nums[left]*nums[i]*nums[right]` with boundary `1`s).",
        "reference": "def max_balloon_coins(nums):\n    a = [1] + nums + [1]; n = len(a)\n    dp = [[0]*n for _ in range(n)]\n    for length in range(2, n):\n        for l in range(0, n - length):\n            r = l + length\n            for k in range(l + 1, r):\n                dp[l][r] = max(dp[l][r], dp[l][k] + dp[k][r] + a[l]*a[k]*a[r])\n    return dp[0][n-1]\n",
        "tests": "assert max_balloon_coins([3,1,5,8]) == 167\nassert max_balloon_coins([1,5]) == 10\nassert max_balloon_coins([7]) == 7\n",
    },
    {
        "id": "code_31_kruskal_mst",
        "prompt": "Write a Python function `mst_weight(n: int, edges: list[tuple[int, int, int]]) -> int` returning the total weight of the Minimum Spanning Tree of an undirected weighted graph on nodes `0..n-1`, or `-1` if disconnected.",
        "reference": "def mst_weight(n, edges):\n    p = list(range(n))\n    def find(x):\n        while p[x] != x: p[x] = p[p[x]]; x = p[x]\n        return x\n    tot = used = 0\n    for u, v, w in sorted(edges, key=lambda e: e[2]):\n        ru, rv = find(u), find(v)\n        if ru != rv: p[ru] = rv; tot += w; used += 1\n    return tot if used == n - 1 else -1\n",
        "tests": "assert mst_weight(4, [(0,1,1),(1,2,2),(2,3,3),(0,3,10),(0,2,4)]) == 6\nassert mst_weight(3, [(0,1,5)]) == -1\nassert mst_weight(1, []) == 0\n",
    },
    {
        "id": "code_32_calc_parens",
        "prompt": "Write a Python function `eval_full_expr(s: str) -> int` evaluating an integer expression with `+`, `-`, `*`, `/` (truncate toward zero), parentheses `(...)`, unary `-`, and spaces.",
        "reference": "def eval_full_expr(s):\n    s = s.replace(' ', ''); pos = 0\n    def parse_expr():\n        nonlocal pos; v = parse_term()\n        while pos < len(s) and s[pos] in '+-':\n            op = s[pos]; pos += 1; rhs = parse_term()\n            v = v + rhs if op == '+' else v - rhs\n        return v\n    def parse_term():\n        nonlocal pos; v = parse_factor()\n        while pos < len(s) and s[pos] in '*/':\n            op = s[pos]; pos += 1; rhs = parse_factor()\n            v = v * rhs if op == '*' else int(v / rhs)\n        return v\n    def parse_factor():\n        nonlocal pos\n        if s[pos] == '-': pos += 1; return -parse_factor()\n        if s[pos] == '+': pos += 1; return parse_factor()\n        if s[pos] == '(':\n            pos += 1; v = parse_expr(); pos += 1; return v\n        start = pos\n        while pos < len(s) and s[pos].isdigit(): pos += 1\n        return int(s[start:pos])\n    return parse_expr()\n",
        "tests": "assert eval_full_expr('(1+(4+5+2)-3)+(6+8)') == 23\nassert eval_full_expr('2 * (3 + 4 * (5 - 2))') == 30\nassert eval_full_expr('-(3 + 2) * 4') == -20\nassert eval_full_expr('10 - 2 * (-3 + 1)') == 14\n",
    },
    {
        "id": "code_33_distinct_subseq",
        "prompt": "Write a Python function `count_distinct_subseq(s: str, t: str) -> int` returning the number of distinct subsequences of `s` that equal `t`.",
        "reference": "def count_distinct_subseq(s, t):\n    m, n = len(s), len(t)\n    dp = [0] * (n + 1); dp[0] = 1\n    for ch in s:\n        for j in range(n, 0, -1):\n            if ch == t[j - 1]: dp[j] += dp[j - 1]\n    return dp[n]\n",
        "tests": "assert count_distinct_subseq('rabbbit', 'rabbit') == 3\nassert count_distinct_subseq('babgbag', 'bag') == 5\nassert count_distinct_subseq('abc', 'abcd') == 0\n",
    },
    {
        "id": "code_34_weighted_intervals",
        "prompt": "Write a Python function `max_job_profit(jobs: list[tuple[int, int, int]]) -> int` where each job is `(start, end, profit)` and non-overlapping jobs satisfy `prev_end <= next_start`. Return the maximum total profit.",
        "reference": "import bisect\ndef max_job_profit(jobs):\n    if not jobs: return 0\n    jobs = sorted(jobs, key=lambda x: x[1])\n    ends = [j[1] for j in jobs]; dp = [0] * (len(jobs) + 1)\n    for i, (s, e, p) in enumerate(jobs, 1):\n        idx = bisect.bisect_right(ends, s, 0, i - 1)\n        dp[i] = max(dp[i - 1], dp[idx] + p)\n    return dp[-1]\n",
        "tests": "assert max_job_profit([(1,3,50),(2,4,10),(3,5,40),(3,6,70)]) == 120\nassert max_job_profit([(1,2,5),(2,3,6),(1,3,10)]) == 11\nassert max_job_profit([]) == 0\n",
    },
    {
        "id": "code_35_median_two_sorted",
        "prompt": "Write a Python function `median_sorted(a: list[int], b: list[int]) -> float` returning the exact median of two sorted integer lists as a float.",
        "reference": "def median_sorted(a, b):\n    if len(a) > len(b): a, b = b, a\n    m, n = len(a), len(b); half = (m + n + 1) // 2; lo, hi = 0, m\n    while lo <= hi:\n        i = (lo + hi) // 2; j = half - i\n        al = a[i-1] if i > 0 else -10**18; ar = a[i] if i < m else 10**18\n        bl = b[j-1] if j > 0 else -10**18; br = b[j] if j < n else 10**18\n        if al <= br and bl <= ar:\n            if (m + n) % 2: return float(max(al, bl))\n            return (max(al, bl) + min(ar, br)) / 2.0\n        elif al > br: hi = i - 1\n        else: lo = i + 1\n",
        "tests": "assert median_sorted([1,3], [2]) == 2.0\nassert median_sorted([1,2], [3,4]) == 2.5\nassert median_sorted([], [5]) == 5.0\nassert median_sorted([1,3,8,9,15], [7,11,18,19,21,25]) == 11.0\n",
    },
    {
        "id": "code_36_alien_order",
        "prompt": "Write a Python function `valid_alien_order(words: list[str]) -> str` deriving a valid character ordering from a lexicographically sorted list of alien words (return `''` if inconsistent; break ties alphabetically for determinism).",
        "reference": "import heapq\ndef valid_alien_order(words):\n    adj = {ch: set() for w in words for ch in w}\n    ind = {ch: 0 for ch in adj}\n    for w1, w2 in zip(words, words[1:]):\n        if len(w1) > len(w2) and w1.startswith(w2): return ''\n        for a, b in zip(w1, w2):\n            if a != b:\n                if b not in adj[a]: adj[a].add(b); ind[b] += 1\n                break\n    pq = [ch for ch, d in ind.items() if d == 0]; heapq.heapify(pq); out = []\n    while pq:\n        u = heapq.heappop(pq); out.append(u)\n        for v in adj[u]:\n            ind[v] -= 1\n            if ind[v] == 0: heapq.heappush(pq, v)\n    return ''.join(out) if len(out) == len(adj) else ''\n",
        "tests": "assert valid_alien_order(['wrt','wrf','er','ett','rftt']) == 'wertf'\nassert valid_alien_order(['z','x','z']) == ''\nassert valid_alien_order(['abc','ab']) == ''\n",
    },
    {
        "id": "code_37_min_jumps",
        "prompt": "Write a Python function `min_jumps(nums: list[int]) -> int` returning the minimum number of jumps to reach the last index from index 0 (`nums[i]` = max jump length from `i`), or `-1` if unreachable.",
        "reference": "def min_jumps(nums):\n    n = len(nums)\n    if n <= 1: return 0\n    jumps = cur_end = farthest = 0\n    for i in range(n - 1):\n        farthest = max(farthest, i + nums[i])\n        if i == cur_end:\n            if farthest <= i: return -1\n            jumps += 1; cur_end = farthest\n            if cur_end >= n - 1: return jumps\n    return jumps if cur_end >= n - 1 else -1\n",
        "tests": "assert min_jumps([2,3,1,1,4]) == 2\nassert min_jumps([2,3,0,1,4]) == 2\nassert min_jumps([3,2,1,0,4]) == -1\nassert min_jumps([0]) == 0\n",
    },
    {
        "id": "code_38_shortest_k_obstacles",
        "prompt": "Write a Python function `shortest_path_clear(grid: list[list[int]], k: int) -> int` returning shortest 4-directional steps from `(0,0)` to `(R-1,C-1)` allowing eliminating at most `k` obstacle cells (`1`s), or `-1` if impossible.",
        "reference": "from collections import deque\ndef shortest_path_clear(grid, k):\n    R, C = len(grid), len(grid[0])\n    if R == 1 and C == 1: return 0\n    q = deque([(0, 0, k, 0)]); best = {(0, 0): k}\n    while q:\n        r, c, rem, d = q.popleft()\n        for dr, dc in ((1,0),(-1,0),(0,1),(0,-1)):\n            nr, nc = r+dr, c+dc\n            if 0 <= nr < R and 0 <= nc < C:\n                nrem = rem - grid[nr][nc]\n                if nrem < 0: continue\n                if nr == R - 1 and nc == C - 1: return d + 1\n                if best.get((nr, nc), -1) < nrem:\n                    best[(nr, nc)] = nrem; q.append((nr, nc, nrem, d + 1))\n    return -1\n",
        "tests": "assert shortest_path_clear([[0,0,0],[1,1,0],[0,0,0],[0,1,1],[0,0,0]], 1) == 6\nassert shortest_path_clear([[0,1,1],[1,1,1],[1,0,0]], 1) == -1\nassert shortest_path_clear([[0,1,0],[1,1,0],[0,0,0]], 2) == 4\n",
    },
    {
        "id": "code_39_max_sliding_median",
        "prompt": "Write a Python function `sliding_window_medians(nums: list[int], k: int) -> list[float]` returning the median of each contiguous window of length `k` as floats.",
        "reference": "import bisect\ndef sliding_window_medians(nums, k):\n    win = sorted(nums[:k]); out = []\n    def med(): return float(win[k//2]) if k % 2 else (win[k//2 - 1] + win[k//2]) / 2.0\n    out.append(med())\n    for i in range(k, len(nums)):\n        win.pop(bisect.bisect_left(win, nums[i - k]))\n        bisect.insort(win, nums[i])\n        out.append(med())\n    return out\n",
        "tests": "assert sliding_window_medians([1,3,-1,-3,5,3,6,7], 3) == [1.0,-1.0,-1.0,3.0,5.0,6.0]\nassert sliding_window_medians([1,2,3,4], 2) == [1.5,2.5,3.5]\n",
    },
    {
        "id": "code_40_min_edit_ops_cost",
        "prompt": "Write a Python function `min_cost_transform(a: str, b: str, ins: int, dele: int, rep: int) -> int` computing the minimum cost to transform string `a` into `b` with custom insert, delete, and replace costs.",
        "reference": "def min_cost_transform(a, b, ins, dele, rep):\n    m, n = len(a), len(b)\n    dp = [j * ins for j in range(n + 1)]\n    for i in range(1, m + 1):\n        cur = [i * dele] + [0] * n\n        for j in range(1, n + 1):\n            c_rep = 0 if a[i-1] == b[j-1] else rep\n            cur[j] = min(dp[j] + dele, cur[j-1] + ins, dp[j-1] + c_rep)\n        dp = cur\n    return dp[n]\n",
        "tests": "assert min_cost_transform('kitten', 'sitting', 1, 1, 1) == 3\nassert min_cost_transform('abc', 'ac', 5, 2, 10) == 2\nassert min_cost_transform('ab', 'cd', 1, 1, 5) == 4\n",
    },
]


def build_extended_python_coding_bench_40() -> list[dict[str, str]]:
    """40 executable Python problems (25 core + 15 hard algorithmic tasks) verified in subprocesses."""
    return build_python_coding_bench() + _HARD_PYTHON_CODING_15


def build_heldout_prose_eval_40() -> list[str]:
    """40 strictly unseen natural-language prose passages for held-out fluency / perplexity evaluation."""
    return list(_PROSE_EVAL_40)


def build_5domain_calibration_sets(gsm_train_json: str | Path | None = None) -> dict[str, list[str]]:
    """Return 5 strictly disjoint, size-balanced calibration corpora (40 texts per domain)."""
    # 1. Math (40 texts from GSM8K train, disjoint from test & MATH-500)
    math_texts: list[str] = []
    if gsm_train_json is not None and Path(gsm_train_json).exists():
        rows = json.loads(Path(gsm_train_json).read_text())[:40]
        for r in rows:
            math_texts.append(
                f"Solve step by step:\n{r['question']}\n"
                f"Carefully set up the equations, perform each arithmetic step, verify units, "
                f"and conclude with the exact answer \\boxed{{{r['gold']}}}."
            )
    else:
        for i in range(40):
            a, b, c = 11 + 3 * i, 5 + 2 * i, 4 + (i % 7)
            ans = (a + b) * c
            math_texts.append(
                f"Problem: A workshop builds {a} units in the morning and {b} units in the afternoon for {c} days. "
                f"Total units = ({a} + {b}) * {c} = {a+b} * {c} = \\boxed{{{ans}}}."
            )

    # 2. Code (40 diverse algorithmic Python snippets, disjoint from all 40 eval tasks)
    code_texts = list(_CAL_CODING_TRACES) + list(_EXTRA_CAL_CODING_20)

    # 3. Tool-Use (40 strict JSON API tool call traces, disjoint from 20 eval tasks)
    tool_texts = list(_CAL_TOOL_TRACES) + list(_EXTRA_CAL_TOOL_25)

    # 4. World Facts (40 rich factual paragraphs bundling cal_core_60 + cal_encyclopedia_40, disjoint from 120 test facts!)
    cal_core_60, _, _, cal_encyc_40 = build_extended_world_knowledge_suite()
    fact_sentences = [f"{it['prompt']}{it['answer']}." for it in cal_core_60] + list(cal_encyc_40)
    # Bundle into 40 crisp multi-fact blocks (~2-3 facts each) so token length matches other domains!
    world_texts: list[str] = []
    n_f = len(fact_sentences)
    for i in range(40):
        lo = (i * n_f) // 40
        hi = ((i + 1) * n_f) // 40
        world_texts.append("World Reference Notes:\n" + " ".join(fact_sentences[lo:hi]))

    # 5. Prose (40 clean natural-language expository essays, disjoint from 40 eval essays!)
    prose_texts = list(_PROSE_CAL_40)

    return {
        "math": math_texts,
        "code": code_texts,
        "tool_use": tool_texts,
        "world_facts": world_texts,
        "prose": prose_texts,
    }


# =============================================================================
# 3. Exact 5-Way Expert Venn Diagram & Modular Spine + Delta Pack Planner
# =============================================================================


def analyze_5way_skill_atlas(
    scores_by_domain: dict[str, np.ndarray],
    keep_ratios: tuple[float, ...] = (0.50, 0.375, 0.25, 0.1875),
) -> dict[str, Any]:
    """Compute exact 5x5 pairwise overlaps, Universal Core intersection, Union size, and Early/Mid/Late profile."""
    domains = list(DOMAINS_5)
    sample = next(iter(scores_by_domain.values()))
    n_layers, n_experts = int(sample.shape[0]), int(sample.shape[1])

    report: dict[str, Any] = {"num_layers": n_layers, "num_experts": n_experts, "by_ratio": {}}

    for keep_r in keep_ratios:
        prune_r = 1.0 - keep_r
        kept: dict[str, np.ndarray] = {
            d: select_kept_experts(scores_by_domain[d], prune_ratio=prune_r, min_keep=8)
            for d in domains
        }
        k_per_layer = int(kept[domains[0]].shape[1])

        # 5x5 pairwise Jaccard & set-overlap (|A ∩ B| / K) matrices
        overlap_mat: dict[str, dict[str, float]] = {d: {} for d in domains}
        for d1 in domains:
            for d2 in domains:
                ov = [len(set(kept[d1][l]) & set(kept[d2][l])) / float(k_per_layer) for l in range(n_layers)]
                overlap_mat[d1][d2] = round(float(np.mean(ov)), 4)

        # Per-layer Venn decomposition: how many domains (0..5) select each expert?
        hist_counts = np.zeros((n_layers, 6), dtype=np.int32)
        union_sizes = np.zeros((n_layers,), dtype=np.int32)
        inter_5_sizes = np.zeros((n_layers,), dtype=np.int32)
        shared_4plus_sizes = np.zeros((n_layers,), dtype=np.int32)
        unique_1_per_domain: dict[str, list[int]] = {d: [] for d in domains}

        for l in range(n_layers):
            sets_l = {d: set(int(x) for x in kept[d][l]) for d in domains}
            u_all = set().union(*sets_l.values())
            union_sizes[l] = len(u_all)
            counts = np.zeros((n_experts,), dtype=np.int32)
            for d in domains:
                for e in sets_l[d]:
                    counts[e] += 1
            for c in range(6):
                hist_counts[l, c] = int(np.sum(counts == c))
            inter_5_sizes[l] = int(hist_counts[l, 5])
            shared_4plus_sizes[l] = int(hist_counts[l, 4] + hist_counts[l, 5])
            for d in domains:
                unique_1_per_domain[d].append(int(sum(1 for e in sets_l[d] if counts[e] == 1)))

        t1, t2 = n_layers // 3, (2 * n_layers) // 3
        report["by_ratio"][f"keep_{int(round(keep_r * 1000)) / 10:.1f}pct"] = {
            "keep_experts_per_layer": k_per_layer,
            "pairwise_overlap_matrix": overlap_mat,
            "mean_universal_all5_experts": round(float(np.mean(inter_5_sizes)), 2),
            "mean_universal_all5_pct_of_pack": round(100.0 * float(np.mean(inter_5_sizes)) / k_per_layer, 1),
            "mean_shared_4plus_experts": round(float(np.mean(shared_4plus_sizes)), 2),
            "mean_shared_4plus_pct_of_pack": round(100.0 * float(np.mean(shared_4plus_sizes)) / k_per_layer, 1),
            "mean_union_all5_experts": round(float(np.mean(union_sizes)), 2),
            "mean_union_all5_pct_of_model": round(100.0 * float(np.mean(union_sizes)) / n_experts, 1),
            "mean_unused_by_all5_experts": round(float(np.mean(hist_counts[:, 0])), 2),
            "mean_unique_to_single_domain": {
                d: round(float(np.mean(unique_1_per_domain[d])), 2) for d in domains
            },
            "layer_depth_profile_universal_all5": {
                "early_third_mean": round(float(np.mean(inter_5_sizes[:t1])), 2),
                "mid_third_mean": round(float(np.mean(inter_5_sizes[t1:t2])), 2),
                "late_third_mean": round(float(np.mean(inter_5_sizes[t2:])), 2),
            },
            "layer_depth_profile_union_all5": {
                "early_third_mean": round(float(np.mean(union_sizes[:t1])), 2),
                "mid_third_mean": round(float(np.mean(union_sizes[t1:t2])), 2),
                "late_third_mean": round(float(np.mean(union_sizes[t2:])), 2),
            },
        }
    return report


def compute_union_expert_sets(kept_a: np.ndarray, kept_b: np.ndarray) -> tuple[list[np.ndarray], float]:
    """Return exact per-layer sorted union of two specialist expert packs plus mean expert count."""
    n_layers = kept_a.shape[0]
    unions: list[np.ndarray] = []
    for l in range(n_layers):
        u = np.array(sorted(set(int(x) for x in kept_a[l]) | set(int(x) for x in kept_b[l])), dtype=np.int32)
        unions.append(u)
    return unions, round(float(np.mean([len(u) for u in unions])), 2)


def build_modular_pack_plan(
    kept_by_domain: dict[str, np.ndarray],
    pin_min_domains: int = 3,
) -> dict[str, Any]:
    """Split specialist packs into an Always-Resident Universal Spine + per-domain SSD Delta Packs!

    Any expert used by >= `pin_min_domains` domains is pinned permanently in RAM (Universal Spine);
    each domain's SSD Delta Pack stores ONLY its remaining non-pinned specialist experts!
    """
    domains = list(kept_by_domain.keys())
    n_layers = int(next(iter(kept_by_domain.values())).shape[0])
    spine_per_layer: list[np.ndarray] = []
    deltas_per_domain: dict[str, list[np.ndarray]] = {d: [] for d in domains}

    for l in range(n_layers):
        counts: dict[int, int] = {}
        sets_l = {}
        for d in domains:
            s = set(int(x) for x in kept_by_domain[d][l])
            sets_l[d] = s
            for e in s:
                counts[e] = counts.get(e, 0) + 1
        spine = sorted(e for e, c in counts.items() if c >= pin_min_domains)
        spine_set = set(spine)
        spine_per_layer.append(np.array(spine, dtype=np.int32))
        for d in domains:
            delta = sorted(e for e in sets_l[d] if e not in spine_set)
            deltas_per_domain[d].append(np.array(delta, dtype=np.int32))

    return {
        "pin_min_domains": pin_min_domains,
        "spine_per_layer": spine_per_layer,
        "deltas_per_domain": deltas_per_domain,
        "mean_spine_experts": round(float(np.mean([len(x) for x in spine_per_layer])), 2),
        "mean_delta_experts": {
            d: round(float(np.mean([len(x) for x in deltas_per_domain[d]])), 2) for d in domains
        },
    }
