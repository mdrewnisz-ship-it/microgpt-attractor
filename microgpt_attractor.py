"""
FTAR-Homeostatic microGPT (compressed)
Homeostasis WITHIN sequences — attractor pulls hidden states toward learned μ
"""
import math, random, time
random.seed(42)

# ── DATA ──
docs = [l.strip() for l in open('input.txt') if l.strip()]
random.shuffle(docs)
chars = sorted(set("".join(docs)))
stoi, itos = {ch:i for i,ch in enumerate(chars)}, {i:ch for i,ch in enumerate(chars)}
BOS, V = len(chars), len(chars)+1
print(f"📚 {len(docs)} docs | 🔤 {V} tokens\n")

# ── AUTOGRAD ──
class Value:
    def __init__(s,data,ch=(),gr=()):
        s.data,s.grad,s.children,s.grads=data,0,ch,gr
    def _w(s,o): return o if isinstance(o,Value) else Value(o)
    def __add__(s,o): o=s._w(o); return Value(s.data+o.data,(s,o),(1,1))
    def __mul__(s,o): o=s._w(o); return Value(s.data*o.data,(s,o),(o.data,s.data))
    def __neg__(s): return s*-1
    def __sub__(s,o): return s+(-o)
    def __truediv__(s,o): return s*o**-1
    def __pow__(s,e): return Value(s.data**e,(s,),(e*s.data**(e-1),))
    def exp(s): v=math.exp(s.data); return Value(v,(s,),(v,))
    def log(s): return Value(math.log(s.data),(s,),(1/s.data,))
    def relu(s): return Value(max(0,s.data),(s,),(float(s.data>0),))
    def backward(s):
        topo,vis=[],set()
        def build(v):
            if v not in vis: vis.add(v); [build(c) for c in v.children]; topo.append(v)
        build(s); s.grad=1
        for v in reversed(topo):
            for c,g in zip(v.children,v.grads): c.grad+=g*v.grad

V0 = Value(0)

# ── HELPERS ──
def softmax(vals):
    m=max(v.data for v in vals); exps=[(v-Value(m)).exp() for v in vals]
    s=sum(exps,V0); return [e/s for e in exps]

def vm(v,M): return [sum((M[j][i]*v[i] for i in range(len(v))),V0) for j in range(len(M))]

def rmsn(x):
    sc=(sum((xi*xi for xi in x),V0)/len(x)+Value(1e-5))**-0.5
    return [xi*sc for xi in x]

# ── MODEL ──
D, H, L, B = 16, 4, 1, 8  # n_embd, n_head, n_layer, block_size
HD = D // H

def rmat(n,m,std=0.02): return [[Value(random.gauss(0,std)) for _ in range(m)] for _ in range(n)]

wte, wpe, lm_head = rmat(V,D), rmat(B,D), rmat(V,D)
attn = {k:[rmat(D,D,std=(0 if k=='o' else 0.02)) for _ in range(L)] for k in 'qkvo'}
mlp1, mlp2 = [rmat(4*D,D) for _ in range(L)], [rmat(D,4*D,std=0) for _ in range(L)]

params = [p for mat in [wte,wpe,lm_head]+[attn[k][l] for k in 'qkvo' for l in range(L)]+mlp1+mlp2
          for row in mat for p in row]
print(f"⚙️  {len(params):,} params | D={D} H={H} L={L} B={B}\n")

# ── FTAR HOMEOSTASIS (no gradients) ──
λ_h, μ_decay = 0.02, 0.95
μ = [0.0]*D

def homeo(state):
    """Pull state → attractor center μ (detached from graph)"""
    return [state[i]-Value(λ_h)*(state[i]-Value(μ[i])) for i in range(D)]

# ── FORWARD (returns logits AND hidden state for μ tracking) ──
def gpt(tok, pos, keys, vals):
    x = rmsn([t+p for t,p in zip(wte[tok], wpe[pos])])
    for li in range(L):
        xr = x; x = rmsn(x)
        q, k, v = vm(x,attn['q'][li]), vm(x,attn['k'][li]), vm(x,attn['v'][li])
        keys[li].append(k); vals[li].append(v)
        xa = []
        for h in range(H):
            s = h*HD
            qh, kh, vh = q[s:s+HD], [ki[s:s+HD] for ki in keys[li]], [vi[s:s+HD] for vi in vals[li]]
            aw = softmax([sum((qh[j]*kh[t][j] for j in range(HD)),V0)/HD**0.5 for t in range(len(kh))])
            xa.extend([sum((aw[t]*vh[t][j] for t in range(len(vh))),V0) for j in range(HD)])
        x = [a+b for a,b in zip(vm(xa,attn['o'][li]), xr)]
        # MLP
        xr = x; x = rmsn(x)
        x = [xi.relu()**2 for xi in vm(x,mlp1[li])]
        x = [a+b for a,b in zip(vm(x,mlp2[li]), xr)]
        # FTAR homeostatic pressure
        x = homeo(x)
    return vm(x, lm_head), x  # ← logits + hidden state

# ── TRAINING ──
lr, β1, β2, eps = 1e-2, 0.9, 0.95, 1e-8
m_buf, v_buf = [0.0]*len(params), [0.0]*len(params)
N = 200

print(f"🏋️  Training {N} steps | 🧲 λ={λ_h} μ_decay={μ_decay}\n")
t0 = time.time()
losses = []

for step in range(N):
    doc = docs[step % len(docs)]
    toks = [BOS] + [stoi[c] for c in doc] + [BOS]
    n = min(B, len(toks)-1)
    keys, vals = [[] for _ in range(L)], [[] for _ in range(L)]

    loss_list = []
    last_h = None  # ← track last hidden state
    for p in range(n):
        logits, h = gpt(toks[p], p, keys, vals)  # ← unpack hidden state
        probs = softmax(logits)
        loss_list.append(-probs[toks[p+1]].log())
        last_h = h

    # Update attractor μ from ACTUAL hidden state (not embeddings)
    if step > 10 and last_h is not None:
        μ[:] = [μ_decay*μ[j] + (1-μ_decay)*last_h[j].data for j in range(D)]

    loss = sum(loss_list, V0) / n
    loss.backward()

    lr_t = lr * 0.5 * (1 + math.cos(math.pi * step / N))
    for i, p in enumerate(params):
        m_buf[i] = β1*m_buf[i] + (1-β1)*p.grad
        v_buf[i] = β2*v_buf[i] + (1-β2)*p.grad**2
        p.data -= lr_t * (m_buf[i]/(1-β1**(step+1))) / ((v_buf[i]/(1-β2**(step+1)))**0.5 + eps)
        p.grad = 0

    losses.append(loss.data)
    if step % 25 == 0 or step < 3:
        print(f"  {step:3d} | loss {loss.data:.4f} | μ_norm {sum(x**2 for x in μ)**0.5:.4f}")

el = time.time()-t0
print(f"\n✅ {el:.1f}s | {losses[0]:.3f}→{losses[-1]:.3f} ({(losses[0]-losses[-1])/losses[0]*100:.0f}% ↓)")
print(f"🧲 Final μ_norm: {sum(x**2 for x in μ)**0.5:.4f}\n")

# ── GENERATION ──
print("="*50+"\nGENERATION — FTAR homeostatic dynamics\n"+"="*50)
for tname, temp in [("Conservative (0.3)",0.3), ("Balanced (0.6)",0.6)]:
    print(f"\n{tname}:")
    for i in range(15):
        keys, vals = [[] for _ in range(L)], [[] for _ in range(L)]
        tok, out = BOS, ""
        for p in range(B):
            logits, _ = gpt(tok, p, keys, vals)  # ← unpack (ignore h)
            probs = softmax([l/Value(temp) for l in logits])
            tok = random.choices(range(V), weights=[p.data for p in probs])[0]
            if tok == BOS: break
            out += itos[tok]
        print(f"  {i+1:2d}. {out}")

print(f"\n🧠 μ_norm={sum(x**2 for x in μ)**0.5:.4f} — learned identity attractor in state space")
