# python verifier.py source/anon/runs/demo
import sys, torch
sys.path.insert(0, "source/anon")
import pretrained as pre

G, arc = pre.load_generator(), pre.load_arcface()
d = sys.argv[1]
w = torch.load("source/anon/runs/mes_photos_inv/latents.pt").cuda()
with torch.no_grad():
    f = pre.id_embed(arc, pre.render(G, w).clamp(-1, 1))                     # identité de l'original (inversion e4e)
    for name, path in [("chiffré", f"{d}/latents_enc.pt"), ("déchiffré", f"{d}/latents_dec.pt"), ("mauvaise clé", f"{d}/wrong/latents_dec.pt")]:
        g = pre.id_embed(arc, pre.render(G, torch.load(path).cuda()).clamp(-1, 1))
        c = (f * g).sum(1)                                                     # cosinus avec l'original
        print(f"{name:13s}", " ".join(f"{v:.2f}" for v in c.tolist()), "| reconnu :", (c > 0.434).tolist())