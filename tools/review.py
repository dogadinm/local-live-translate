"""Blind side-by-side review of translators by a person who knows the target language.

    python -m tools.review runs/review-01 runs/mt-nllb runs/mt-opus runs/mt-eurollm-9b-c0 ...

Writes <dir>/review.html: for each sentence the source and every system's
translation, shuffled and unlabelled. Pick the best one and tick each
translation that gets the meaning wrong. Progress is kept in the browser;
"Итоги" reveals which system is which and counts wins and errors.

All runs must translate the same recognised sentences (use tools.retranslate
on one run), otherwise rows would not line up.
"""
import argparse
import html
import json
import random
from pathlib import Path

from tools.runs import final_subtitles, load_summary

PAGE = """<!doctype html>
<html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Слепое сравнение переводов</title>
<style>
  :root { --bg:#fafafa; --fg:#1d1d1f; --muted:#6e6e73; --card:#fff; --line:#d9d9de; --pick:#e7f1ff; --pickb:#2f6fdf; --bad:#b3261e; }
  @media (prefers-color-scheme: dark) { :root { --bg:#161618; --fg:#ececf0; --muted:#9a9aa2; --card:#1f1f23; --line:#34343a; --pick:#1d2a44; --pickb:#6ea0ff; --bad:#ff8a80; } }
  body { margin:0; background:var(--bg); color:var(--fg); font:16px/1.5 system-ui, "Segoe UI", sans-serif; }
  main { max-width: 860px; margin: 0 auto; padding: 24px 16px 80px; }
  h1 { font-size: 22px; margin: 0 0 4px; } p.lead { color: var(--muted); margin: 0 0 20px; }
  .item { background: var(--card); border: 1px solid var(--line); border-radius: 10px; padding: 14px 16px; margin: 14px 0; }
  .src { font-weight: 600; margin-bottom: 10px; } .num { color: var(--muted); font-weight: 400; margin-right: 6px; }
  .cand { display: flex; gap: 10px; align-items: flex-start; border: 1px solid var(--line); border-radius: 8px; padding: 8px 10px; margin: 6px 0; cursor: pointer; }
  .cand.picked { background: var(--pick); border-color: var(--pickb); }
  .cand .text { flex: 1; } .cand label { color: var(--bad); font-size: 13px; white-space: nowrap; cursor: pointer; }
  .tag { display: none; font-size: 12px; color: var(--muted); margin-left: 6px; }
  body.revealed .tag { display: inline; }
  .bar { position: sticky; bottom: 0; background: var(--bg); border-top: 1px solid var(--line); padding: 10px 16px; display: flex; gap: 10px; align-items: center; justify-content: center; flex-wrap: wrap; }
  button { font: inherit; padding: 6px 14px; border-radius: 8px; border: 1px solid var(--line); background: var(--card); color: var(--fg); cursor: pointer; }
  table { border-collapse: collapse; margin: 16px auto; } td, th { border: 1px solid var(--line); padding: 6px 12px; text-align: right; } th:first-child, td:first-child { text-align: left; }
  #progress { color: var(--muted); }
</style></head><body>
<main>
<h1>Какой перевод лучше?</h1>
<p class="lead">Для каждой фразы нажмите на лучший перевод. Отметьте «ошибка смысла» у каждого перевода, который искажает смысл.
Переводы перемешаны и не подписаны. Одинаковые переводы показаны один раз. Ответы сохраняются в этом браузере.</p>
<div id="items"></div>
<div id="results"></div>
</main>
<div class="bar"><span id="progress"></span><button id="reveal">Итоги</button><button id="export">Скачать ответы (JSON)</button><button id="reset">Сбросить</button></div>
<script>
const DATA = __DATA__;
const KEY = "review:" + DATA.id;
let state = {};
try { state = JSON.parse(localStorage.getItem(KEY) || "{}"); } catch (e) {}
function save() { try { localStorage.setItem(KEY, JSON.stringify(state)); } catch (e) {} update(); }
const box = document.getElementById("items");
DATA.items.forEach((item, i) => {
  const s = state[i] || (state[i] = {best: null, bad: []});
  const div = document.createElement("div"); div.className = "item";
  div.innerHTML = `<div class="src"><span class="num">${i + 1}.</span></div>`;
  div.querySelector(".src").append(item.source);
  item.candidates.forEach((c, j) => {
    const row = document.createElement("div"); row.className = "cand" + (s.best === j ? " picked" : "");
    const text = document.createElement("div"); text.className = "text"; text.textContent = c.text;
    const tag = document.createElement("span"); tag.className = "tag"; tag.textContent = "— " + c.systems.join(", "); text.append(tag);
    const label = document.createElement("label"); const box2 = document.createElement("input"); box2.type = "checkbox";
    box2.checked = s.bad.includes(j); label.append(box2, " ошибка смысла");
    label.addEventListener("click", e => e.stopPropagation());
    box2.addEventListener("change", () => { s.bad = box2.checked ? [...new Set([...s.bad, j])] : s.bad.filter(x => x !== j); save(); });
    row.addEventListener("click", () => { s.best = j; div.querySelectorAll(".cand").forEach((r, k) => r.classList.toggle("picked", k === j)); save(); });
    row.append(text, label); div.append(row);
  });
  box.append(div);
});
function update() {
  const done = DATA.items.filter((_, i) => state[i] && state[i].best !== null).length;
  document.getElementById("progress").textContent = `Оценено: ${done} из ${DATA.items.length}`;
}
document.getElementById("reveal").onclick = () => {
  document.body.classList.add("revealed");
  const stats = {}; DATA.systems.forEach(n => stats[n] = {wins: 0, bad: 0});
  DATA.items.forEach((item, i) => {
    const s = state[i]; if (!s) return;
    item.candidates.forEach((c, j) => c.systems.forEach(n => {
      if (s.best === j) stats[n].wins += 1;
      if (s.bad.includes(j)) stats[n].bad += 1;
    }));
  });
  const rows = DATA.systems.map(n => `<tr><td>${n}</td><td>${stats[n].wins}</td><td>${stats[n].bad}</td></tr>`).join("");
  document.getElementById("results").innerHTML = `<h1>Итоги</h1><table><tr><th>Система</th><th>Лучший перевод</th><th>Ошибок смысла</th></tr>${rows}</table><p class="lead">Если у нескольких систем одинаковый перевод, победа засчитывается каждой.</p>`;
  document.getElementById("results").scrollIntoView({behavior: "smooth"});
};
document.getElementById("export").onclick = () => {
  const blob = new Blob([JSON.stringify({id: DATA.id, systems: DATA.systems, items: DATA.items, answers: state}, null, 2)], {type: "application/json"});
  const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = "review-answers.json"; a.click();
};
document.getElementById("reset").onclick = () => { if (confirm("Сбросить все ответы?")) { state = {}; save(); location.reload(); } };
update();
</script></body></html>
"""


def label(run: str) -> str:
    profile = load_summary(run)["metadata"].get("profile", {})
    return profile.get("mt") if profile.get("name") == "retranslate" else Path(run).name


def build(output: Path, runs: list[str], seed: int = 1) -> Path:
    tables = {label(run): final_subtitles(run) for run in runs}
    lengths = {len(rows) for rows in tables.values()}
    sources = {tuple(r["source_text"] for r in rows) for rows in tables.values()}
    if len(lengths) != 1 or len(sources) != 1:
        raise SystemExit("Runs do not share the same source sentences; build them with tools.retranslate")
    rng = random.Random(seed)
    items = []
    first = next(iter(tables.values()))
    for i, row in enumerate(first):
        merged: dict[str, list[str]] = {}
        for system, rows in tables.items():
            merged.setdefault((rows[i]["text"] or "").strip(), []).append(system)
        candidates = [{"text": text, "systems": systems} for text, systems in merged.items()]
        rng.shuffle(candidates)
        items.append({"source": row["source_text"], "candidates": candidates})
    data = {"id": output.name, "systems": list(tables), "items": items}
    output.mkdir(parents=True, exist_ok=False)
    page = PAGE.replace("__DATA__", json.dumps(data, ensure_ascii=False).replace("</", "<\\/"))
    path = output / "review.html"
    path.write_text(page, encoding="utf-8")
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path, help="New directory for review.html")
    parser.add_argument("runs", nargs="+")
    args = parser.parse_args(argv)
    path = build(args.output, args.runs)
    print(f"Open {path.resolve()} in a browser")


if __name__ == "__main__":
    main()
