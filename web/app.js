const EXAMPLES = [
  { q: "Mji mkuu wa nchi ambayo Mlima Kilimanjaro unapatikana ni upi?", zh: "乞力马扎罗山所在国家的首都是？" },
  { q: "Rais wa kwanza wa nchi yenye Hifadhi ya Serengeti alikuwa nani?", zh: "塞伦盖蒂所在国家的首任总统是谁？" },
  { q: "Lugha rasmi ya Kenya ina asili gani?", zh: "肯尼亚的官方语言起源于哪里？" },
  { q: "Mji mkuu wa nchi yenye makao makuu ya Jumuiya ya Afrika Mashariki ni upi?", zh: "东非共同体总部所在国家的首都是？（3 跳）" },
  { q: "Mji mkuu wa nchi ambayo Mlima Fuji unapatikana ni upi?", zh: "不可回答问题：检验幻觉抑制/拒答" }
];

const $ = (id) => document.getElementById(id);
let THR = null;
const MODE_LABELS = {
  full: "完整系统", fused_nocal: "无校准融合", naive: "朴素 RAG",
  astar: "仅 A*", mcts: "仅 MCTS", bm25: "BM25 检索", tfidf: "TF-IDF 检索"
};
const REL_LABELS = {
  mji_mkuu: "首都", jiji_kubwa: "最大城市", iko_katika: "位于",
  inapakana: "毗邻", rais_kwanza: "首任总统", rais_sasa: "现任总统",
  mtu_mashuhuri: "著名人物", lugha_rasmi: "官方语言", asili: "起源",
  makao_makuu: "总部所在地", mwanachama: "成员国", mwanzo: "起始地"
};

function initExamples() {
  const box = $("examples");
  EXAMPLES.forEach((e, i) => {
    const b = document.createElement("button");
    b.className = "ex";
    b.innerHTML = `<span class="n">0${i + 1}</span><span>${e.zh}<span class="sw">${e.q}</span></span>`;
    b.onclick = () => { $("q").value = e.q; $("q").focus(); };
    box.appendChild(b);
  });
  $("q").value = EXAMPLES[0].q;
}

async function loadStats() {
  try {
    const r = await fetch("/api/health");
    const d = await r.json();
    $("statusText").textContent = "服务就绪";
    document.querySelector(".dot").classList.add("ok");
    const s = d.stats;
    THR = s.threshold;
    $("dataset").innerHTML = [
      ["文档知识卡", s.docs], ["实体", s.entities], ["事实三元组", s.triples],
      ["测试问题", s.test_questions]
    ].map(([k, v]) => `<div><b>${v}</b><span>${k}</span></div>`).join("");
  } catch (e) {
    $("statusText").textContent = "服务未连接";
  }
}

const esc = (s) => String(s ?? "").replace(/[&<>"']/g, c =>
  ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

function render(d) {
  $("empty").hidden = true;
  $("result").hidden = false;
  $("latency").textContent = `单次推理 ${d.latency_ms} ms`;
  const card = $("answerCard");
  card.classList.toggle("abstain", d.abstain);
  $("answer").textContent = d.answer;
  const pct = Math.round(d.confidence * 100);
  $("confFill").style.width = pct + "%";
  $("confText").textContent = `置信度 ${d.confidence.toFixed(3)}` +
    (THR ? ` · τ=${THR.toFixed(2)}` : "");
  $("tags").innerHTML =
    `<span class="tag hl">${esc(MODE_LABELS[d.mode] || d.mode)}</span>` +
    `<span class="tag">${d.abstain ? "已拒答：证据不足" : "已作答"}</span>` +
    `<span class="tag">末跳关系 ${esc(REL_LABELS[d.expected_rel] || d.expected_rel || "—")}</span>` +
    `<span class="tag">${d.path.length} 跳路径</span>`;

  // 推理路径：节点 -> 关系 -> 节点
  const nodes = d.abstain ? [] : (d.path_nodes || []);
  const rels = d.relations_zh || [];
  let html = "";
  if (d.abstain) {
    html = '<span style="color:var(--warn);font-size:12px">证据不足，已拒答：不输出推理路径，避免将低可信候选误当结论。</span>';
  } else if (!nodes.length) {
    html = '<span style="color:var(--sub);font-size:12px">该模式未生成推理路径（纯检索/规则抽取）。</span>';
  } else {
    nodes.forEach((n, i) => {
      html += `<span class="node ${i === 0 ? "start" : ""} ${i === nodes.length - 1 ? "end" : ""}">${esc(n)}</span>`;
      if (i < rels.length) {
        html += `<span class="edge"><span class="rel">${esc(rels[i])}</span><span class="arrow">──▶</span></span>`;
      }
    });
  }
  $("path").innerHTML = html;
  $("pathMeta").textContent = d.abstain ? "置信度门控已触发" :
    (d.path.length ? `${d.path.length} 跳推理路径` : "");

  $("evidence").innerHTML = (d.evidence || []).map(e =>
    `<div class="ev"><div class="ev-head"><b>${esc(e.doc_id)} · ${esc(e.title)}` +
    (e.title_zh ? ` <span style="color:var(--sub);font-weight:400">(${esc(e.title_zh)})</span>` : "") +
    `</b><span class="sc">${e.score.toFixed(3)}</span></div><p>${esc(e.text)}</p></div>`
  ).join("") || '<span style="color:var(--sub);font-size:12px">无</span>';

  $("candidates").innerHTML = (d.candidates || []).map((c, i) =>
    `<div class="cand"><b>${i + 1}. ${esc(c.answer)}</b><span>score ${c.score.toFixed(3)} · ${c.length} 跳</span></div>`
  ).join("");
}

async function ask() {
  const q = $("q").value.trim();
  if (!q) { $("q").focus(); return; }
  const btn = $("run");
  btn.disabled = true;
  btn.innerHTML = '<span class="btn-icon">◌</span> 推理中…';
  try {
    const r = await fetch("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question: q, mode: $("mode").value })
    });
    const d = await r.json();
    if (d.error) throw new Error(d.error);
    render(d);
  } catch (e) {
    alert("请求失败：" + e.message);
  } finally {
    btn.disabled = false;
    btn.innerHTML = '<span class="btn-icon">▶</span> 开始推理';
  }
}

initExamples();
loadStats();
$("run").onclick = ask;
$("q").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) ask();
});
