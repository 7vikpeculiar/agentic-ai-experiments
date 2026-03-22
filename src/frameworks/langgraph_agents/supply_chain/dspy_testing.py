import dspy

# Local Ollama model (ensure Ollama is running: ollama run llama3.1:8b)
lm = dspy.LM("ollama_chat/llama3.1:8b", api_base="http://localhost:11434", api_key="")
dspy.configure(lm=lm)


def lookup_threat_intel(indicator: str) -> str:
    """Mock: Look up threat intelligence for an indicator."""
    return f"Mock intel for {indicator}: potentially malicious"
def query_logs(query: str) -> str:
    """Mock: Search and analyze security logs."""
    return f"Mock logs for '{query}': suspicious activity detected"
# Handful of synthetic test cases (alert -> expected response)
# In practice, derive from real logs or annotate failures;
# aim for 100+ for better optimization
trainset = [
    dspy.Example(alert='''Suspicious login attempt from IP 203.0.113.45 to
admin account.''',
    response='''Lookup threat intel for IP, query logs for activity,
triage as true positive, isolate host if malicious.''')
    .with_inputs('alert'),
    dspy.Example(alert="Unusual file download from URL example.com/malware.exe.",
    response='''Lookup threat intel for URL and hash, query logs
for endpoint activity, triage as true positive, isolate
host.''').with_inputs('alert'),
    dspy.Example(alert="High network traffic to domain suspicious-site.net.",
    response='''Lookup threat intel for domain, query logs for
network and firewall, triage as false positive if
benign.''').with_inputs('alert'),
    dspy.Example(alert='''Alert: Potential phishing email with attachment
hash abc123.''',
    response='''Lookup threat intel for hash, query logs for email
and endpoint, triage as true positive, send analyst
response.''').with_inputs('alert'),
    dspy.Example(alert='''Anomaly in user behavior: multiple failed logins from
new device.''',
    response='''Query logs for authentication, lookup threat intel
for device IP, triage as true positive if pattern matches
attack.''').with_inputs('alert')
]

# Lenient metric: keyword overlap instead of exact match.
# Key phrases from SOC responses: lookup, query, triage, isolate, etc.
def response_keyword_match(example, pred, trace=None):
    gold = getattr(example, "response", None)
    out = getattr(pred, "response", None)
    if gold is None or out is None:
        return False
    g, p = gold.strip().lower(), out.strip().lower()
    if g == p:
        return True
    # Require at least 2 key phrases from gold to appear in pred
    phrases = ["lookup", "query", "triage", "intel", "logs", "isolate", "positive", "malicious"]
    hits = sum(1 for phrase in phrases if phrase in g and phrase in p)
    return hits >= 2


def _debug_pred_vs_example(react_module, examples, n=2):
    """Print model output vs expected for inspection."""
    print("\n--- Debug: pred vs expected (first %d) ---" % n)
    for ex in examples[:n]:
        pred = react_module(alert=ex.alert)
        gold = getattr(ex, "response", "")
        out = getattr(pred, "response", "")
        print("ALERT:", ex.alert[:60] + "..." if len(ex.alert) > 60 else ex.alert)
        print("EXPECTED:", gold[:120] + "..." if len(gold) > 120 else gold)
        print("GOT:     ", out[:120] + "..." if len(out) > 120 else out)
        print("-" * 50)


# Define ReAct module for SOC incident handling
react = dspy.ReAct("alert -> response", tools=[lookup_threat_intel, query_logs])

# Inspect model output before optimization
_debug_pred_vs_example(react, trainset, n=2)

# Optimizer with lenient keyword-overlap metric
tp = dspy.MIPROv2(metric=response_keyword_match, auto="light", num_threads=24)
optimized_react = tp.compile(react, trainset=trainset)

# Inspect model output after optimization
_debug_pred_vs_example(optimized_react, trainset, n=2)
