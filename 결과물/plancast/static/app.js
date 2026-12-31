/* PlanCast — 화면 (생산 관리자용): 생산 현황, 품목, 생산 계획, 계획 점검, 내보내기 */
(() => {
  const $app = document.getElementById("app");
  const $sheetRoot = document.getElementById("sheet-root");
  const $toast = document.getElementById("toast");
  const DAYS = 6;      // 월~토
  const UNIT = "";   // 완제품 단위는 BOX (item_info_202612010922.csv). 12/7 붙였다가 화면이 지저분해서 뺌. 다시 붙이려면 " BOX"
  const state = { user: null, savedId: "", credits: [], filter: "전체", query: "", fc: {}, plan: null,
                  exp: { level: "all", h: 4 }, showAllItems: false,
                  ui: "desk", sort: {}, itemView: "week", hideZero: true, mine: null, makeFilter: "전체", planQuery: "", trendG: "전체", grain: "week", trendCache: {},
                  viz: { comp: "seg", trend: "line", pg: "table", heat: "heat" }, xp: { mode: "view", fmt: "xlsx", level: "all", grain: "week", start: "", end: "", cal: null }, bounds: null };
  const GRAIN_T = { day: "일별 생산량 및 4주 예측", week: "주별 생산량 및 4주 예측", month: "월별 생산량 및 이번 달 예측" };   // 12/22 팀(팀 문서 Codex 표 1~3)
  // 12/17: 카드 보기 없앰 (웹 전용, MES형 화면 하나로)
  const desktop = () => matchMedia("(min-width: 1024px)").matches;
  const isDesk = () => state.ui === "desk";

  // [아이콘 배경, 아이콘 글자색, 글자, 그래프 색] — 그래프 색 6개는 색약 검사 통과한 순서(면류→냉쫄면류→떡볶이→수제비→떡류→떡국떡)
  const GROUP_STYLE = {
    "면류": ["#E2F6F1", "#00785F", "면", "#00b894"], "냉쫄면류": ["#EEEBFC", "#5136C2", "냉", "#6a4ce2"],
    "떡볶이": ["#FEEDE4", "#B4501C", "볶", "#f47230"], "수제비": ["#E6F0FC", "#1B64BE", "수", "#257de0"],
    "떡류": ["#FDF3DC", "#8A5D00", "떡", "#f2a600"], "떡국떡": ["#E3F4E6", "#0B6E1C", "국", "#008a17"],
    "기타": ["#F2F4F6", "#6B7684", "기", "#8B95A1"],
  };
  const gColor = (g) => (GROUP_STYLE[g] || GROUP_STYLE["기타"])[3];
  const ICON = {
    home: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 10.5L12 3l9 7.5V20a1 1 0 0 1-1 1h-5v-6h-6v6H4a1 1 0 0 1-1-1z"/></svg>',
    items: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="4" width="18" height="16" rx="3"/><path d="M7 9h10M7 13h10M7 17h6"/></svg>',
    plan: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="4" y="3" width="16" height="18" rx="3"/><path d="M8.5 12l2.5 2.5 4.5-5"/></svg>',
    make: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="5" width="18" height="16" rx="3"/><path d="M3 10h18M8 3v4M16 3v4M8 15h3"/></svg>',
    floor: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 21V10l5 3V10l5 3V6l8 4v11z"/><path d="M7 17h2M12 17h2M17 17h2"/></svg>',
    arch: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="3" width="7" height="6" rx="1"/><rect x="14" y="3" width="7" height="6" rx="1"/><rect x="8.5" y="15" width="7" height="6" rx="1"/><path d="M6.5 9v3h11V9M12 12v3"/></svg>',
    data: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 15V3M7 8l5-5 5 5"/><path d="M4 15v4a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-4"/></svg>',
    export: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 3v12M7 10l5 5 5-5M5 21h14"/></svg>',
    search: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round"><circle cx="11" cy="11" r="7"/><path d="M20 20l-3.5-3.5"/></svg>',
    check: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3.2" stroke-linecap="round" stroke-linejoin="round"><path d="M5 12.5l4.5 4.5L19 7.5"/></svg>',
    download: '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"><path d="M12 4v11M7 10l5 5 5-5M5 20h14"/></svg>',
    excel: '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><rect x="4" y="3" width="16" height="18" rx="3"/><path d="M9 8l6 8M15 8l-6 8"/></svg>',
    sort: '<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"><path d="M8 10l4-4 4 4M8 14l4 4 4-4"/></svg>',
    chev: '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M9 6l6 6-6 6"/></svg>',
  };
  const LOGO = '<svg width="30" height="30" viewBox="0 0 34 34"><rect width="34" height="34" rx="5" fill="#2F6FD0"/><rect x="8" y="17" width="4" height="9" fill="#fff"/><rect x="15" y="12" width="4" height="14" fill="#fff"/><rect x="22" y="8" width="4" height="18" fill="#fff" opacity=".6"/></svg>';

  // ---------- 도우미 ----------
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const fmt = (n) => (n == null ? "-" : Math.round(n).toLocaleString("ko-KR"));
  const qty = (n) => `${fmt(n)}${UNIT}`;
  const perDay = (n) => Math.round(n / DAYS);
  const chg = (v) => {   // 증감: ▲12% / ▼44% / -
    if (v == null) return '<span class="delta flat">-</span>';
    if (Math.abs(v) < 0.5) return '<span class="delta flat">0%</span>';
    return `<span class="delta ${v > 0 ? "up" : "down"}">${v > 0 ? "▲" : "▼"}${Math.abs(v).toFixed(0)}%</span>`;
  };
  const dq = (d) => (d == null ? '<span class="delta flat">-</span>' : Math.round(d) === 0 ? '<span class="delta flat">0</span>'
    : `<span class="delta ${d > 0 ? "up" : "down"}">${d > 0 ? "▲" : "▼"}${fmt(Math.abs(d))}</span>`);
  const kpi = (label, value, cls = "") => `<div class="kpi ${cls}"><div class="k">${label}</div><div class="v num">${value}</div></div>`;
  const media = () => "";   // 12/16: 분류/품목 사진 뺌 (글자만)
  // 범위 이름: 기준모델 = 참고 범위, 팀 모델 = 예측 범위 (P10~P90, 분류 단위만) — 서버 /api/me의 range
  const RL = () => state.range?.label || "참고 범위", RS = () => state.range?.short || "참고 범위";
  const RN = () => state.range?.note || "참고 범위 = 최근 4주 흔들림(통계적 신뢰구간 아님)", RI = () => state.range?.item !== false;
  // 팀 모델일 때 역할 한 줄 (12/7 결정: 계획을 대신하지 않고, 이번 주 계획 점검 + 2~3주 앞 사전 전망)
  const ROLE = () => (state.range?.item === false ? "PlanCast는 생산계획 대체용이 아닌 점검용. 이번 주 계획 점검과 2~3주 앞 사전 전망에 활용 (4주 앞은 참고)" : "");
  const weekLabel = (fc) => `${fc.start.slice(5)}(월) – ${fc.week_end}(토)`;

  async function api(path, opts = {}) {
    const res = await fetch(path, { credentials: "same-origin", headers: { "Content-Type": "application/json" }, ...opts });
    if (res.status === 401 && path !== "/api/login") { state.user = null; render(); throw new Error("login"); }
    if (!res.ok) { const j = await res.json().catch(() => ({})); throw new Error(j.detail || "오류 발생"); }
    const type = res.headers.get("Content-Type") || "";
    if (path.startsWith("/api/") && type.includes("text/html")) throw new Error("예전 서버가 켜져 있습니다. 서버를 끄고(Ctrl+C) 다시 켜 주세요.");
    return res;
  }
  function toast(msg) {
    $toast.textContent = msg; $toast.classList.add("show");
    clearTimeout(toast.t); toast.t = setTimeout(() => $toast.classList.remove("show"), 2200);
  }
  function countUp(root = document) {   // 숫자는 효과 없이 바로 보여 주기
    root.querySelectorAll("[data-count]").forEach((el) => { el.textContent = Number(el.dataset.count).toLocaleString("ko-KR"); });
  }
  const grow = (root) => requestAnimationFrame(() => requestAnimationFrame(() =>
    root.querySelectorAll("[data-w]").forEach((el) => { el.style.width = el.dataset.w + "%"; })));

  // ---------- 바텀 시트 (팝업) ----------
  function openSheet(html, drawer = isDesk() && desktop()) {
    $sheetRoot.innerHTML = `<div class="backdrop ${drawer ? "light" : ""}"></div><div class="sheet ${drawer ? "drawer" : ""}" role="dialog" aria-modal="true"><div class="grab"></div>${html}
      <button class="btn ghost sheet-close">닫기</button></div>`;
    const bd = $sheetRoot.querySelector(".backdrop"), sh = $sheetRoot.querySelector(".sheet");
    requestAnimationFrame(() => { bd.classList.add("show"); sh.classList.add("show"); countUp(sh); grow(sh); });
    bd.onclick = closeSheet; sh.querySelector(".sheet-close").onclick = closeSheet;
    let y0 = null;   // 아래로 끌어서 닫기
    sh.addEventListener("touchstart", (e) => { if (sh.scrollTop <= 0) y0 = e.touches[0].clientY; }, { passive: true });
    sh.addEventListener("touchmove", (e) => { if (y0 != null && e.touches[0].clientY - y0 > 0) sh.style.transform = `translate(-50%, ${e.touches[0].clientY - y0}px)`; }, { passive: true });
    sh.addEventListener("touchend", (e) => { if (y0 == null) return; const dy = e.changedTouches[0].clientY - y0; y0 = null; sh.style.transform = ""; if (dy > 110) closeSheet(); });
    return sh;
  }
  function closeSheet() {
    const bd = $sheetRoot.querySelector(".backdrop"), sh = $sheetRoot.querySelector(".sheet");
    if (!sh) return;
    bd.classList.remove("show"); sh.classList.remove("show");
    setTimeout(() => { $sheetRoot.innerHTML = ""; }, 320);
  }
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeSheet(); });

  // ---------- 화면 틀 ----------
  const TABS_ALL = [["home", "생산 현황"], ["items", "품목"], ["make", "생산 계획"], ["plan", "계획 점검"], ["floor", "현장"], ["data", "데이터 넣기"], ["arch", "시스템 구성"]];
  // 12/17 3차 멘토링: 예측 점검은 공장 사람이 볼 화면이 아니라 뺌 (정확도는 챗봇에 물어보기). 12/22: 화면 코드도 지움
  // 12/17: 탭을 보고용(대표 보고, 자료 뽑기)과 실무용(현장 담당이 매일 쓰는 화면)으로 나눔. 그래프 모양 고르기는 보고용에만
  // 12/21: 비전 AI(품질)는 앱에서 빼고 보고서로만 씀
  const NAV = [["보고용", ["home", "plan"]], ["실무용", ["items", "make", "floor", "data"]], ["안내", ["arch"]]];
  const tabName = (id) => (TABS_ALL.find(([t]) => t === id) || [, ""])[1];
  const route = () => { const r = location.hash.replace("#/", "") || "home"; return TABS_ALL.some(([id]) => id === r) ? r : "home"; };
  function shell(inner) {
    const r = route();
    return `<header class="topbar"><div class="crumb"><span>${esc(tabName(r))}</span></div>
      <div class="top-end">${state.base ? `<span class="base-info">기준 주 <b>${esc(state.base)}</b></span><span class="base-info">데이터 <b>${esc(state.period)}</b></span>` : ""}
      <button class="user-btn" id="me" aria-label="내 정보">${esc(state.user.name)}</button></div></header>
      <main id="view">${inner}</main>
      <nav class="tabbar"><div class="side-brand">${LOGO}<div><b>PlanCast</b><small>생산 예측 관리</small></div></div>
        ${NAV.map(([grp, ids]) => `<div class="nav-grp">${grp}</div>${ids.map((id) =>
          `<a class="tab ${r === id ? "on" : ""}" href="#/${id}">${ICON[id]}<span>${esc(tabName(id))}</span></a>`).join("")}`).join("")}</nav>`;
  }
  function bindShell() {
    ensureChat();
    document.getElementById("me").onclick = () => {
      const sh = openSheet(`<div class="profile"><div class="avatar">${esc(state.user.name.slice(0, 1))}</div>
        <div><h3>${esc(state.user.name)}</h3><div class="s-sub">${esc(state.user.role)} 계정, ${esc(state.user.id)}</div></div></div>
        <div class="kv"><span>데이터</span><span>${esc(state.plan?.period || "제공 데이터")}</span></div>
        <div class="kv"><span>예측 모델</span><span>${esc(state.fc.group?.model || "기준모델")}</span></div>
        <a class="kv" href="#/data" id="go-data"><span>데이터 넣기</span><span class="muted">새 MES/검색량/공휴일 ›</span></a>
        <label class="kv toggle"><span>글자 크게 보기</span><input type="checkbox" id="big" ${document.body.classList.contains("big") ? "checked" : ""}><i></i></label>
        ${state.credits.length ? `<details class="credits"><summary>사진 출처</summary>${state.credits.map((c) =>
          `<div>${esc(c.group)}: <a href="${esc(c.page)}" target="_blank" rel="noopener">${esc(c.title)}</a>, ${esc(c.author)}, ${esc(c.license)}</div>`).join("")}<div>위키미디어 공용</div></details>` : ""}
        <button class="btn ghost" id="logout" style="margin-top:22px">로그아웃</button>`);
      sh.querySelector(".sheet-close").remove();
      sh.querySelector("#big").onchange = (e) => {
        document.body.classList.toggle("big", e.target.checked);
        try { localStorage.setItem("pc_big", e.target.checked ? "1" : ""); } catch { /* 저장 안 돼도 괜찮음 */ }
      };
      sh.querySelector("#logout").onclick = async () => {
        await api("/api/logout", { method: "POST" }); closeSheet(); state.user = null; state.fc = {}; state.plan = null;
        document.getElementById("cb-root")?.remove();
        toast("로그아웃했습니다."); render();
      };
    };
  }
  const skeleton = () => `<div style="margin-top:22px"><div class="skel" style="height:22px;width:45%"></div>
    <div class="skel" style="height:150px;margin-top:14px;border-radius:24px"></div>
    ${'<div class="skel" style="height:96px;margin-top:12px;border-radius:22px"></div>'.repeat(3)}</div>`;

  // ---------- 챗봇 (12/4, 규칙 기반): 바깥 AI 없이 앱 데이터로만 답함, 질문 기록은 저장 안 함 (새로 고침하면 사라짐) ----------
  const CHAT_EX = ["지난달 생산이 줄어든 이유가 뭐야?", "지난주 생산 얼마나 늘었어?", "이번 주 떡볶이 얼마나 만들어?", "계획보다 많이 만든 품목은?", "냉면1kg 요즘 왜 안 만들어?", "뭐 물어볼 수 있어?"];
  // ---------- 챗봇 싸리 (12/17 이름 바꿈, 12/16, 팀 캐릭터 기획서: 쌀알 몸체, 새싹 안테나, AI 바이저, 가슴 그래프) ----------
  // 표정: base 기본, think 분석 중, up 생산 증가, down 생산 감소, warn 주의, done 분석 완료
  let chgN = 0;
  function chilgabi(mood = "base", size = 40) {
    const cid = `chgb${++chgN}`;   // 그림마다 다른 id (숨긴 버튼의 clipPath를 다른 그림이 빌려 쓰지 않게)
    const face = {
      base: '<circle cx="42" cy="56" r="3.4" fill="#334B43"/><circle cx="58" cy="56" r="3.4" fill="#334B43"/><path d="M45 62q5 4 10 0" stroke="#334B43" stroke-width="2.2" fill="none" stroke-linecap="round"/>',
      think: '<circle cx="44" cy="54" r="3" fill="#334B43"/><circle cx="60" cy="54" r="3" fill="#334B43"/><path d="M46 63h8" stroke="#334B43" stroke-width="2.2" stroke-linecap="round"/>',
      up: '<path d="M38.5 57q3.5-5 7 0M54.5 57q3.5-5 7 0" stroke="#334B43" stroke-width="2.4" fill="none" stroke-linecap="round"/><path d="M44 61q6 6 12 0" stroke="#334B43" stroke-width="2.2" fill="#334B43" stroke-linecap="round"/>',
      down: '<circle cx="42" cy="56" r="3.2" fill="#334B43"/><circle cx="58" cy="56" r="3.2" fill="#334B43"/><path d="M38 52.5l7-2M62 52.5l-7-2" stroke="#334B43" stroke-width="2" stroke-linecap="round"/><path d="M46 63.5h8" stroke="#334B43" stroke-width="2.2" stroke-linecap="round"/>',
      warn: '<circle cx="42" cy="56" r="3.8" fill="#334B43"/><circle cx="58" cy="56" r="3.8" fill="#334B43"/><ellipse cx="50" cy="63" rx="2.6" ry="2.2" fill="#334B43"/>',
      done: '<path d="M38.5 56q3.5 3.5 7 0M54.5 56q3.5 3.5 7 0" stroke="#334B43" stroke-width="2.4" fill="none" stroke-linecap="round"/><path d="M45 61.5q5 4 10 0" stroke="#334B43" stroke-width="2.2" fill="none" stroke-linecap="round"/>',
    }[mood] || "";
    const visor = mood === "warn" ? "#FBE3D6" : mood === "think" ? "#DCE9F7" : "#DDF3E6";
    const chest = mood === "up" ? '<path d="M44 95l4-4 3 2 5-5" stroke="#54784B" stroke-width="2" fill="none" stroke-linecap="round" stroke-linejoin="round"/>'
      : mood === "down" ? '<path d="M44 88l4 4 3-2 5 5" stroke="#5A8BC0" stroke-width="2" fill="none" stroke-linecap="round" stroke-linejoin="round"/>'
      : mood === "warn" ? '<path d="M50 87v5" stroke="#D9743A" stroke-width="2.4" stroke-linecap="round"/><circle cx="50" cy="95.5" r="1.4" fill="#D9743A"/>'
      : mood === "done" ? '<path d="M45 91.5l3.5 3.5 6.5-7" stroke="#54784B" stroke-width="2.2" fill="none" stroke-linecap="round" stroke-linejoin="round"/>'
      : '<rect x="44" y="91" width="3" height="5" rx=".8" fill="#54784B"/><rect x="48.5" y="88.5" width="3" height="7.5" rx=".8" fill="#54784B"/><rect x="53" y="86" width="3" height="10" rx=".8" fill="#54784B"/>';
    return `<svg class="chg" width="${size}" height="${size * 1.15}" viewBox="0 0 100 115" aria-hidden="true">
      <ellipse cx="50" cy="111" rx="24" ry="3.5" fill="#DDE3D7"/>
      <rect x="37" y="96" width="9" height="13" rx="3" fill="#54784B"/><rect x="54" y="96" width="9" height="13" rx="3" fill="#54784B"/>
      <ellipse cx="21" cy="78" rx="6" ry="9" transform="rotate(25 21 78)" fill="#FFF5DC" stroke="#A8957A" stroke-width="2"/>
      <ellipse cx="80" cy="70" rx="6" ry="9" transform="rotate(-30 80 70)" fill="#FFF5DC" stroke="#A8957A" stroke-width="2"/>
      <defs><clipPath id="${cid}"><ellipse cx="50" cy="66" rx="29" ry="37"/></clipPath></defs>
      <ellipse cx="50" cy="66" rx="29" ry="37" fill="#FFF5DC"/>
      <rect x="15" y="82" width="70" height="30" fill="#6F9563" clip-path="url(#${cid})"/>
      <ellipse cx="50" cy="66" rx="29" ry="37" fill="none" stroke="#A8957A" stroke-width="2.2"/>
      <path d="M50 30C44 24 41 17 45 11c6 3 8 11 5 19z" fill="#6F9563" stroke="#334B43" stroke-width="1.6"/>
      <path d="M51 30c2-8 9-13 17-12-2 8-9 12-17 12z" fill="#9BBE75" stroke="#334B43" stroke-width="1.6"/>
      <rect x="29" y="45" width="42" height="23" rx="11.5" fill="#334B43"/><rect x="32.5" y="48" width="35" height="17" rx="8.5" fill="${visor}"/>
      ${face}
      <ellipse cx="33" cy="73" rx="4" ry="2.2" fill="#E9AD9B"/><ellipse cx="67" cy="73" rx="4" ry="2.2" fill="#E9AD9B"/>
      <rect x="41" y="83" width="18" height="15" rx="3.5" fill="#F4F8EF" stroke="#334B43" stroke-width="1.6"/>${chest}
    </svg>`;
  }

  function ensureChat() {
    if (document.getElementById("cb-root")) return;
    const root = document.createElement("div");
    root.id = "cb-root";
    root.innerHTML = `<button class="cb-fab" id="cb-fab" aria-label="싸리 챗봇 열기">${chilgabi("base", 30)}<span>챗봇 상담</span></button>
      <section class="cb-panel" id="cb-panel" role="dialog" aria-label="싸리 챗봇" hidden>
        <header class="cb-h"><div class="cb-who"><span class="cb-av" id="cb-av">${chilgabi("base", 38)}</span><div><b>싸리 <em>생산 관리 도우미</em></b><small>앱 데이터로만 답변</small></div></div><button class="cb-x" id="cb-x" aria-label="닫기">✕</button></header>
        <div class="cb-log" id="cb-log" aria-live="polite"></div>
        <div class="cb-ex" id="cb-ex">${CHAT_EX.map((q) => `<button data-q="${esc(q)}">${esc(q)}</button>`).join("")}</div>
        <form class="cb-in" id="cb-in"><input id="cb-q" maxlength="200" placeholder="예: 9월 면류 왜 줄었어?" autocomplete="off"><button type="submit">보내기</button></form>
      </section>`;
    document.body.appendChild(root);
    const panel = root.querySelector("#cb-panel"), log = root.querySelector("#cb-log"), input = root.querySelector("#cb-q");
    const open = (v) => { panel.hidden = !v; root.querySelector("#cb-fab").hidden = v; if (v) { if (!log.children.length) say("bot", { text: "안녕하세요, 싸리예요. 생산 실적, 예측, 계획을 물어보세요. 숫자는 앱 데이터(완제품, 제공 데이터 기준)에서만 가져와요.", follow: [], mood: "base" }); input.focus(); } };
    root.querySelector("#cb-fab").onclick = () => open(true);
    root.querySelector("#cb-x").onclick = () => open(false);
    function say(who, a) {
      const el = document.createElement("div");
      el.className = `cb-m ${who}`;
      const mood = a.mood || "base";
      if (who === "me") el.textContent = a;
      else el.innerHTML = `${a.mood_msg ? `<div class="cb-mood ${mood}">${esc(a.mood_msg)}</div>` : ""}<div>${esc(a.text)}</div>${a.chart ? chatChartSVG(a.chart, a.text) : ""}${chatBullets(a)}
        ${a.basis ? `<div class="cb-basis">${esc(a.basis)}</div>` : ""}
        ${a.calc ? `<details class="cb-sql"><summary>계산 방법 보기</summary><pre>${esc(a.calc)}</pre></details>` : ""}
        ${a.follow && a.follow.length ? `<div class="cb-follow">${a.follow.slice(0, 4).map((q) => `<button data-q="${esc(q)}">${esc(q)}</button>`).join("")}</div>` : ""}`;
      if (who === "me") log.appendChild(el);
      else {   // 싸리 얼굴 + 말풍선, 머리말 얼굴도 같은 표정으로
        const row = document.createElement("div"); row.className = "cb-row";
        row.innerHTML = `<span class="cb-face">${chilgabi(mood, 30)}</span>`; row.appendChild(el); log.appendChild(row);
        root.querySelector("#cb-av").innerHTML = chilgabi(mood, 38);
      }
      el.querySelectorAll("[data-q]").forEach((b) => b.onclick = () => ask(b.dataset.q));
      if (a && a.chart) bindChatChart(el, a.chart);
      log.scrollTop = log.scrollHeight;
    }
    async function ask(q) {
      q = (q || "").trim();
      if (!q) return;
      say("me", q); input.value = "";
      const wait = document.createElement("div"); wait.className = "cb-row";
      wait.innerHTML = `<span class="cb-face">${chilgabi("think", 30)}</span><div class="cb-m bot cb-wait">데이터를 분석하고 있어요…</div>`;
      root.querySelector("#cb-av").innerHTML = chilgabi("think", 38);
      log.appendChild(wait); log.scrollTop = log.scrollHeight;
      try { const a = await (await api("/api/chat", { method: "POST", body: JSON.stringify({ q }) })).json(); wait.remove(); say("bot", a); }
      catch (err) { wait.remove(); if (err.message !== "login") say("bot", { text: "지금은 답할 수 없어요. 서버가 켜져 있는지 확인해 주세요.", follow: [], mood: "warn" }); }
    }
    root.querySelectorAll("#cb-ex [data-q]").forEach((b) => b.onclick = () => ask(b.dataset.q));
    root.querySelector("#cb-in").onsubmit = (e) => { e.preventDefault(); ask(input.value); };
    document.addEventListener("keydown", (e) => { if (e.key === "Escape" && !panel.hidden) open(false); });
  }

  // ---------- 로그인 ----------
  function renderLogin() {
    $app.innerHTML = `<div class="login">
      <div class="brand rise">${LOGO}<b>PlanCast</b></div>
      <h1 class="rise" style="--i:1">생산 관리 로그인</h1>
      <form id="lf" class="rise" style="--i:2" autocomplete="on">
        <div class="field"><label for="uid">아이디</label><input id="uid" name="username" autocomplete="username" value="${esc(state.savedId)}" placeholder="아이디 입력"></div>
        <div class="field"><label for="pw">비밀번호</label><input id="pw" name="password" type="password" autocomplete="current-password" placeholder="비밀번호 입력"></div>
        <div class="checks">
          <label class="check"><input type="checkbox" id="rid" ${state.savedId ? "checked" : ""}><span class="box">${ICON.check}</span>아이디 저장</label>
          <label class="check"><input type="checkbox" id="keep"><span class="box">${ICON.check}</span>로그인 유지</label>
        </div>
        <button class="btn" type="submit">로그인</button>
      </form>
      <div class="foot">시연용</div></div>`;
    if (state.savedId) document.getElementById("pw").focus(); else document.getElementById("uid").focus();
    document.getElementById("lf").onsubmit = async (e) => {
      e.preventDefault();
      const f = e.target, btn = f.querySelector("button");
      btn.disabled = true;
      try {
        const res = await api("/api/login", { method: "POST", body: JSON.stringify({
          id: f.uid.value, password: f.pw.value, remember_id: f.rid.checked, keep: f.keep.checked }) });
        state.user = (await res.json()).user;
        location.hash = "#/home"; render(); toast(`${state.user.name}님, 로그인했습니다.`);
      } catch (err) {
        f.classList.remove("shake"); void f.offsetWidth; f.classList.add("shake"); toast(err.message);
      } finally { btn.disabled = false; }
    };
  }

  // ---------- 데이터 ----------
  async function loadForecast(level) {
    if (!state.fc[level]) state.fc[level] = await (await api(`/api/forecast?level=${level}&h=4`)).json();
    return state.fc[level];
  }
  const itemsOf = (g) => state.fc.item.rows.filter((r) => r.group === g && r.next > 0).sort((a, b) => b.next - a.next);

  // ---------- 생산 안내 (홈) ----------
  async function renderHome() {
    $app.innerHTML = shell(skeleton()); bindShell();
    const [g] = await Promise.all([loadForecast("group"), loadForecast("item"), loadExplain()]);
    const totalChange = g.last_total ? (g.next_total / g.last_total - 1) * 100 : null;
    const rows = [...g.rows].sort((a, b) => b.next - a.next);
    const top = rows[0];
    const view = document.getElementById("view");
    view.innerHTML = `
      <div class="hello rise hello-row"><span>생산 현황</span><button class="btn-s sm" id="xl">${ICON.download}내보내기</button></div>
      ${ROLE() ? `<p class="note rise" style="margin:2px 4px 10px">${ROLE()}</p>` : ""}
      <div class="guide rise" style="--i:1">
        <div class="g-week">이번 주, ${weekLabel(g)}</div>
        <div class="k-main">이번 주 예측값</div>
        <div class="v-main num"><span data-count="${g.next_total}">${fmt(g.next_total)}</span>${UNIT}</div>
        <div class="kpis">
          ${kpi("지난주 생산량", qty(g.last_total))}
          ${kpi("증감", chg(totalChange))}
          ${kpi("일평균(참고)", qty(perDay(g.next_total)))}
          ${kpi("예측값 1위 분류", `${esc(top.name)} <span class="share">${g.next_total ? Math.round(top.next / g.next_total * 100) : 0}%</span>`)}
        </div>
      </div>
      <div class="section-title rise" style="--i:3"><h2>분류별</h2><span>이번 주 예측값 많은 순</span></div>
      <div class="cat-list">${rows.map((r, i) => `
        <button class="cat-row rise" style="--i:${i + 4}" data-key="${esc(r.key)}">
          ${media(r.photo, r.key, "cat-thumb")}
          <div class="mid"><div class="t1">${esc(r.name)}${stopChip(r)}</div>
            <div class="mini"><span>지난주 <b class="num">${qty(r.last)}</b></span><span>일평균 <b class="num">${qty(perDay(r.next))}</b></span></div></div>
          <div class="end"><div class="lbl">이번 주 예측값</div><div class="big num"><span data-count="${r.next}">${fmt(r.next)}</span></div><div>${chg(r.change)}</div></div>
          <span class="chev">${ICON.chev}</span>
        </button>`).join("")}</div>
      <p class="note rise" style="--i:9">일평균 = 주간 예측값 ÷ 6일(참고용, 몰아서 만드는 품목은 실제와 다름), 예측 모델: ${esc(g.model)}</p>`;
    countUp(view);
    view.querySelectorAll(".cat-row").forEach((el) => el.onclick = () => openGroupSheet(el.dataset.key));
  }

  // 품목 단위 2~4주 앞 참고 문구 (12/7 결정 #22: 4주 예상은 남기고 문구)
  const ITEM_NOTE = () => (state.range?.item === false ? `<p class="note" style="margin:4px 0 8px">참고: 품목 단위 2~4주 앞은 단순 평균과 비슷하거나 더 부정확. 품목은 이번 주 숫자 위주로 확인</p>` : "");
  function trendBlock(r) {
    return isDesk() ? `<div class="section-title" style="margin-top:24px"><h2 style="font-size:17px">생산량과 4주 예측값</h2><span>합계 ${qty(r.total)}</span></div>
      ${trendLegend()}<div class="chart" data-trend="${esc(r.key)}"></div>` : weeksBlock(r);
  }
  function mountTrend(sh, r) {
    const box = sh.querySelector("[data-trend]"); if (!box) return;
    requestAnimationFrame(() => drawTrend(box, r.history, r.weeks, true));
  }
  function weeksBlock(r) {
    const max = Math.max(...r.weeks.map((w) => w.upper), 1);
    return `<div class="section-title" style="margin-top:24px"><h2 style="font-size:17px">4주 사전 전망</h2><span>합계 ${qty(r.total)}</span></div>
      ${r.weeks.map((w, i) => `<div class="wk"><div class="w">${i === 0 ? "이번 주" : i === 1 ? "다음 주" : w.week + " 주"}</div>
        <div class="b"><i data-w="${(w.pred / max * 100).toFixed(1)}"></i></div>
        <div class="n"><b class="num">${qty(w.pred)}</b><div>일평균 ${fmt(perDay(w.pred))}</div></div></div>`).join("")}`;
  }
  function historyBlock(r, open = false) {
    return `<details class="more-box" ${open ? "open" : ""}><summary>지난 8주 계획, 실적</summary>
      <div class="pair head"><div>주</div><div>계획</div><div>실적</div><div>달성률</div></div>
      ${[...r.history].reverse().map((h) => `<div class="pair"><div class="muted">${h.week}</div><div class="num">${fmt(h.plan)}</div>
        <div class="num"><b>${fmt(h.value)}</b></div><div>${rate(h.value, h.plan)}</div></div>`).join("")}
      <div class="muted" style="font-size:12.5px;margin-top:10px">${r.range_ok === false ? "" : `이번 주 ${RS()} ${qty(r.lower)} – ${qty(r.upper)}, `}최근 4주 평균 ${qty(r.recent)}</div></details>`;
  }

  // 예측 근거 (회사 요청): 팀 모델이 붙었을 때만, 모델팀 SHAP "평소 대비" 파일에서
  async function loadExplain() {
    if (state.explain === undefined) { try { state.explain = await (await api("/api/explain")).json(); } catch { state.explain = { available: false }; } }
    return state.explain;
  }
  // 12/7: 근거 파일의 기준 주가 앱 기준 주(이번 주)와 같으면 그대로, 다르거나 없으면 "다를 수 있어요"
  const whyWeek = (e) => {
    const base = state.fc.group && state.fc.group.start_iso;   // start는 "2026.10.12" 꼴이라 근거 파일 week_start("2026-10-12")와 비교는 start_iso로 (12/7 검증에서 찾음)
    if (!e.week) return "근거 파일에 기준 주 없음. 이번 주 예측과 기준 주가 다를 수 있음";
    return e.week === base ? `${esc(e.week)} 주 예측 기준` : `${esc(e.week)} 주 예측 기준. 이번 주와 기준 주 다름`;
  };
  function whyBlock(key) {
    const e = state.explain, g = e && e.available && e.groups[key];
    if (!g) return "";
    const li = (arr, up) => arr.length ? arr.map((x) => `<li><span class="why-${up ? "up" : "down"}">${up ? "▲" : "▼"} ${Math.abs(x.pct)}%</span>${esc(x.label)}</li>`).join("") : '<li class="muted">없음</li>';
    return `<div class="why-box"><div class="why-h">예측 근거 <small class="muted">평소(학습 기간 평균)와 비교</small></div>
      <div class="why-cols"><div><b>예측값 상승 요인</b><ul>${li(g.up, true)}</ul></div><div><b>예측값 하락 요인</b><ul>${li(g.down, false)}</ul></div></div>
      <p class="muted why-note">% = 그 칸 때문에 예측이 평소보다 대략 몇 % 오르내렸는지, SHAP 분석 결과, ${whyWeek(e)}</p></div>`;
  }
  function openGroupSheet(key) {
    const r = state.fc.group.rows.find((x) => x.key === key);
    const items = itemsOf(key);
    const sh = openSheet(`
      ${media(r.photo, r.key, "banner")}
      <h3>${esc(r.name)}</h3><div class="s-sub">이번 주, ${weekLabel(state.fc.group)}</div>
      <div class="kpis sheet-kpis">
        ${kpi("이번 주 예측값", `<span data-count="${r.next}">${fmt(r.next)}</span>${UNIT}`, "hl")}
        ${kpi("지난주 생산량", qty(r.last))}
        ${kpi("증감", dq(r.next - r.last))}
        ${kpi("일평균(참고)", qty(perDay(r.next)))}
      </div>
      <div class="section-title" style="margin-top:22px"><h2 style="font-size:17px">품목별</h2><span>${items.length}개 품목</span></div>
      <div class="tbl">
        <div class="tr th"><div>품목</div><div>지난주</div><div>이번 주</div><div>일평균</div></div>
        ${items.length ? items.map((it) => `<button class="tr" data-item="${esc(it.key)}"><div class="nm">${esc(it.name)}</div>
          <div class="num muted">${fmt(it.last)}</div><div class="num"><b>${fmt(it.next)}</b></div><div class="num">${fmt(perDay(it.next))}</div></button>`).join("")
          : '<div class="empty">이번 주 예측값이 있는 품목 없음</div>'}
      </div>
      ${whyBlock(r.key)}${trendBlock(r)}${historyBlock(r, isDesk())}`);
    mountTrend(sh, r);
    sh.querySelectorAll("[data-item]").forEach((el) => el.onclick = () => { closeSheet(); setTimeout(() => openItemSheet(el.dataset.item), 330); });
  }

  function openItemSheet(key) {
    const r = state.fc.item.rows.find((x) => x.key === key);
    const sh = openSheet(`
      ${media(r.photo, r.group, "banner")}
      <h3>${esc(r.name)}</h3><div class="s-sub">${esc(r.group)} / 품목코드 ${esc(r.key)} / 이번 주 ${weekLabel(state.fc.item)}</div>
      <div class="kpis sheet-kpis">
        ${kpi("이번 주 예측값", r.next ? `<span data-count="${r.next}">${fmt(r.next)}</span>${UNIT}` : "생산 없음", "hl")}
        ${kpi("지난주 생산량", r.last ? qty(r.last) : "생산 없음")}
        ${kpi("증감", dq(r.next - r.last))}
        ${kpi("일평균(참고)", qty(perDay(r.next)))}
      </div>
      ${trendBlock(r)}${ITEM_NOTE()}${historyBlock(r, isDesk())}`);
    mountTrend(sh, r);
  }

  // ---------- 품목 ----------
  async function renderItems() {
    $app.innerHTML = shell(skeleton()); bindShell();
    const fc = await loadForecast("item");
    const groups = ["전체", ...new Set(fc.rows.map((r) => r.group))];
    const view = document.getElementById("view");
    view.innerHTML = `
      <div class="hello rise hello-row"><span>품목별 예측값</span><button class="btn-s sm" id="xl">${ICON.download}내보내기</button></div>
      <div class="muted rise" style="--i:1;font-size:14px;margin:-2px 2px 4px">이번 주 ${weekLabel(fc)}, 예측값 많은 순</div>
      <label class="search rise" style="--i:2">${ICON.search}<input id="q" placeholder="품목명 검색" value="${esc(state.query)}" enterkeyhint="search"></label>
      <div class="filters rise" style="--i:3">${groups.map((g) => `<button class="pill ${state.filter === g ? "on" : ""}" data-g="${esc(g)}">${esc(g)}</button>`).join("")}</div>
      <div class="list rise" id="items" style="margin-top:12px;--i:4"></div>`;
    const draw = () => {
      const q = state.query.trim();
      const rows = fc.rows.filter((r) => (state.filter === "전체" || r.group === state.filter) && (!q || r.name.includes(q)))
        .sort((a, b) => b.next - a.next);
      document.getElementById("items").innerHTML = rows.length ? rows.map((r) => `
        <button class="row ${r.next === 0 ? "dim" : ""}" data-key="${esc(r.key)}">${media(r.photo, r.group, "thumb")}
          <div class="mid"><div class="t1">${esc(r.name)}${stopChip(r)}</div>
            <div class="mini"><span>지난주 <b class="num">${qty(r.last)}</b></span><span>일평균 <b class="num">${qty(perDay(r.next))}</b></span></div></div>
          <div class="end"><div class="lbl">이번 주 예측값</div><div class="v1 num">${r.next ? qty(r.next) : "-"}</div><div>${chg(r.change)}</div></div></button>`).join("")
        : '<div class="empty">검색 결과 없음</div>';
      document.querySelectorAll("#items .row").forEach((el) => el.onclick = () => openItemSheet(el.dataset.key));
    };
    view.querySelector("#q").oninput = (e) => { state.query = e.target.value; draw(); };
    view.querySelectorAll(".pill").forEach((p) => p.onclick = () => {
      state.filter = p.dataset.g; view.querySelectorAll(".pill").forEach((x) => x.classList.toggle("on", x === p)); draw();
    });
    draw();
  }

  // ---------- 계획 점검 (관리자) ----------
  async function renderPlan() {
    $app.innerHTML = shell(skeleton()); bindShell();
    if (!state.plan) state.plan = await (await api("/api/plan")).json();
    const p = state.plan, C = 2 * Math.PI * 48;
    const itemRows = state.showAllItems ? p.items : p.items.slice(0, 5);
    const row = (r, kind, i) => `<button class="row rise" style="--i:${i}" data-kind="${kind}" data-key="${esc(r.key)}">
        ${media(r.photo, r.group, "thumb")}
        <div class="mid"><div class="t1">${esc(r.name)}${stopChip(r)}</div><div class="bar ${r.hit >= 50 ? "" : "lime"}"><i data-w="${r.hit}"></i></div></div>
        <div class="end"><div class="v1 num">${r.hit.toFixed(0)}%</div><div class="v2 muted">합계 ${r.diff == null ? "-" : (r.diff > 0 ? "+" : "") + r.diff.toFixed(1) + "%"}</div></div></button>`;
    const view = document.getElementById("view");
    view.innerHTML = `
      <div class="hello rise hello-row"><span>기존 생산계획 점검</span><button class="btn-s sm" id="xl">${ICON.download}내보내기</button></div>
      <div class="card rise" style="--i:1"><div class="ring-wrap">
        <div class="ring"><svg width="112" height="112"><circle class="bg" cx="56" cy="56" r="48" fill="none" stroke-width="12"/>
          <circle class="fg" cx="56" cy="56" r="48" fill="none" stroke-width="12" stroke-dasharray="${C}" stroke-dashoffset="${C}" data-off="${C * (1 - p.hit / 100)}"/></svg>
          <div class="label"><span><span data-count="${p.hit}">${fmt(p.hit)}</span><small>%</small></span></div></div>
        <div><div style="font-size:17px;font-weight:800;line-height:1.4">계획 대비 오차<br>±10% 이내</div>
          <div class="muted" style="font-size:13px;margin-top:6px">완제품, 품목/날짜별 ${fmt(p.n)}건, ${p.period}<br>실적은 작업지시 계획 날짜 기준</div></div></div></div>
      <div class="stats">
        <div class="stat rise" style="--i:2"><div class="k">실적 합계 − 계획 합계</div><div class="v num">${p.diff > 0 ? "+" : ""}${p.diff}%</div></div>
        <div class="stat rise" style="--i:3"><div class="k">생산 실적 없는 계획 건수</div><div class="v num">${fmt(p.plan_only)}</div></div>
        <div class="stat rise" style="--i:4"><div class="k">계획 없이 생산</div><div class="v num">${fmt(p.result_only)}</div></div></div>
      <div class="section-title rise" style="--i:5"><h2>분류별 정확도</h2><span>낮은 순</span></div>
      <div class="list">${p.groups.map((r, i) => row(r, "g", i + 6)).join("")}</div>
      <div class="section-title rise" style="--i:10"><h2>자주 빗나간 품목</h2><span>기록 10일 이상</span></div>
      <div class="list">${itemRows.map((r, i) => row(r, "i", i + 11)).join("")}
        ${p.items.length > 5 ? `<button class="more" id="more">${state.showAllItems ? "접기" : `${p.items.length - 5}개 더 보기`}</button>` : ""}</div>`;
    countUp(view); grow(view);
    requestAnimationFrame(() => requestAnimationFrame(() => { const fg = view.querySelector(".ring .fg"); fg.style.strokeDashoffset = fg.dataset.off; }));
    view.querySelectorAll(".row").forEach((el) => el.onclick = () => openPlanSheet(el.dataset.kind, el.dataset.key));
    const more = document.getElementById("more");
    if (more) more.onclick = () => { state.showAllItems = !state.showAllItems; renderPlan(); };
  }
  function openPlanSheet(kind, key) {
    const r = (kind === "g" ? state.plan.groups : state.plan.items).find((x) => x.key === key);
    openSheet(`${media(r.photo, r.group, "banner")}<h3>${esc(r.name)}</h3><div class="s-sub">계획과 실적, 최근 8주</div>
      <div class="stats" style="margin:18px 0 8px">
        <div class="stat" style="background:#F7F8FA"><div class="k">±10% 안에 든 비율</div><div class="v num">${r.hit.toFixed(0)}%</div></div>
        <div class="stat" style="background:#F7F8FA"><div class="k">계획 합계</div><div class="v num">${fmt(r.plan)}</div></div>
        <div class="stat" style="background:#F7F8FA"><div class="k">실적 합계</div><div class="v num">${fmt(r.result)}</div></div></div>
      <div class="pair head"><div>주</div><div>계획</div><div>실적</div><div>차이</div></div>
      ${r.weeks.map((w) => { const d = w.plan ? (w.result / w.plan - 1) * 100 : null;
        return `<div class="pair"><div class="muted">${w.week}</div><div class="num">${fmt(w.plan)}</div><div class="num"><b>${fmt(w.result)}</b></div>
          <div>${d == null ? '<span class="muted">-</span>' : `<span class="delta ${Math.abs(d) <= 10 ? "flat" : d > 0 ? "ach-over" : "ach-under"}">${d > 0 ? "+" : ""}${d.toFixed(0)}%</span>`}</div></div>`; }).join("")}
      <p class="muted" style="font-size:12.5px;margin-top:14px">차이가 ±10% 안이면 회색, 실적이 계획보다 적으면 빨강, 많으면 파랑</p>`);
  }



  // =====================================================================
  // 표 보기 (데스크탑 우선) — 정렬/검색/필터 표, 오른쪽 상세 패널, 화면 표 그대로 엑셀
  // =====================================================================
  const pct = (a, b) => (b ? (a / b - 1) * 100 : null);
  function rate(result, plan) {   // 달성률: 실적 ÷ 계획
    if (!plan) return '<span class="muted">-</span>';
    const v = result / plan * 100, off = Math.abs(v - 100);
    return `<span class="delta ${off <= 10 ? "flat" : v > 100 ? "ach-over" : "ach-under"}">${v.toFixed(0)}%</span>`;
  }
  const signed = (n) => (n == null ? "-" : `${n > 0 ? "+" : ""}${fmt(n)}`);
  const dot = (g) => `<i class="gdot" style="background:${gColor(g)}"></i>`;
  const stopChip = (r) => [   // 품목 표시 칩: 전처리/item_flags.csv (12/1 팀 결정)
    r.seasonal ? `<span class="stop-chip season" title="여름 등 한철에만 만드는 품목. 생산 중단 아님">계절 품목</span>` : "",
    r.stopped ? `<span class="stop-chip" title="최근 4주 생산 기록 없음">4주째 생산 없음</span>` : "",
    r.batch ? `<span class="stop-chip batch" title="생산 주 비율 50% 미만. 분류별 예측 권장">몰아서 생산</span>` : "",
    r.fixed ? `<span class="stop-chip fixed" title="계획 수량이 대부분 100으로 고정됨. 실적 단위 확인 필요. 계획 정확도 계산에 포함">계획 100 고정</span>` : "",
  ].join("");
  const nameCell = (r) => `<div class="cell-nm" title="${esc(r.name)}">${esc(r.name)}${stopChip(r)}<small>${r.group ? dot(r.group) : ""}${esc(r.key)}</small></div>`;
  // 12/7: 수량 화면 설명 줄에 단위 표시
  const pageHead = (title, sub, actions = "") => `<div class="page-head rise"><div><h1>${title}</h1><div class="sub">${sub}${UNIT ? `, 수량 단위${UNIT}` : ""}</div></div>
    <div class="actions">${actions}</div></div>`;
  const xlBtn = (id = "xl") => `<button class="btn-s" id="${id}">${ICON.download}내보내기</button>`;

  // 표 그리기: cols = [{k, label, num, v(r) 정렬값, html(r) 칸 내용, xs: [[엑셀 칸 이름, fn]]}]
  function sortRows(id, cols, rows, def) {
    const s = state.sort[id] || def;
    if (!s) return rows;
    const c = cols.find((x) => x.k === s.k);
    if (!c) return rows;
    const val = c.v || ((r) => r[c.k]);
    return [...rows].sort((a, b) => {
      const x = val(a), y = val(b);
      if (x == null && y == null) return 0; if (x == null) return 1; if (y == null) return -1;
      return (typeof x === "string" ? x.localeCompare(y, "ko") : x - y) * (s.dir === "asc" ? 1 : -1);
    });
  }
  function table(id, cols, rows, def, { click = true, empty = "해당 품목 없음", foot = "" } = {}) {
    const s = state.sort[id] || def || {};
    const th = cols.map((c) => `<th class="${c.num ? "r" : ""} ${c.hm ? "hm" : ""} ${c.nosort ? "" : "sortable"} ${s.k === c.k ? "on " + s.dir : ""}" data-k="${c.k}"
      style="${c.w ? `width:${c.w}` : ""}"><span>${c.label}${c.nosort ? "" : `<em>${ICON.sort}</em>`}</span></th>`).join("");
    const body = rows.length ? rows.map((r) => `<tr class="${click ? "click" : ""} ${r._dim ? "dim" : ""}" data-key="${esc(r.key)}">${cols.map((c) =>
      `<td class="${c.num ? "r num" : ""} ${c.hm ? "hm" : ""} ${c.cls || ""}">${c.html ? c.html(r) : esc(r[c.k])}</td>`).join("")}</tr>`).join("")
      : `<tr><td colspan="${cols.length}" class="empty">${empty}</td></tr>`;
    return `<div class="dt-wrap"><table class="dt" data-id="${id}"><thead><tr>${th}</tr></thead><tbody>${body}</tbody>${foot}</table></div>`;
  }
  function bindTable(root, id, def, redraw, onRow) {
    const t = root.querySelector(`table[data-id="${id}"]`);
    if (!t) return;
    t.querySelectorAll("th.sortable").forEach((th) => th.onclick = () => {
      const cur = state.sort[id] || def || {};
      state.sort[id] = { k: th.dataset.k, dir: cur.k === th.dataset.k && cur.dir === "desc" ? "asc" : "desc" };
      redraw();
    });
    if (onRow) t.querySelectorAll("tbody tr.click").forEach((tr) => tr.onclick = (e) => {
      if (e.target.closest("input")) return; onRow(tr.dataset.key);
    });
  }
  function toolbar(groups, filter, query, extra = "") {
    return `<div class="toolbar rise" style="--i:2">
      <label class="search sm">${ICON.search}<input id="q" placeholder="품목명/코드 검색" value="${esc(query)}"></label>
      <div class="seg" id="gf">${groups.map((g) => `<button class="${filter === g ? "on" : ""}" data-g="${esc(g)}">${g === "전체" ? "전체" : dot(g) + esc(g)}</button>`).join("")}</div>
      ${extra}</div>`;
  }
  const matchQ = (r, q) => !q || r.name.includes(q) || String(r.key).includes(q);
  const groupNames = () => ["전체", ...GROUP_ORDER_UI.filter((g) => state.fc.item.rows.some((r) => r.group === g))];
  const GROUP_ORDER_UI = ["면류", "냉쫄면류", "떡볶이", "수제비", "떡류", "떡국떡", "기타"];
  const weekName = (i, w) => (i === 0 ? "이번 주" : i === 1 ? "다음 주" : `${w.week} 주`);

  // 공통 칸
  const C = {
    name: { k: "name", label: "품목", v: (r) => r.name, html: nameCell, xs: [["품목코드", (r) => r.key], ["품목", (r) => r.name]] },
    group: { k: "group", label: "분류", v: (r) => r.group, html: (r) => `${dot(r.group)}${esc(r.group)}`, w: "96px", hm: true },
    last: { k: "last", label: "지난주 생산량", num: true, html: (r) => `<span class="muted">${fmt(r.last)}</span>` },
    next: { k: "next", label: "이번 주 예측값", num: true, html: (r) => `<b>${r.next ? fmt(r.next) : "-"}</b>` },
    change: { k: "change", label: "증감", num: true, v: (r) => r.next - r.last, html: (r) => dq(r.next - r.last), x: (r) => r.next - r.last },
    day: { k: "day", label: "일평균(참고)", num: true, v: (r) => r.next, html: (r) => fmt(perDay(r.next)), x: (r) => perDay(r.next) },
    range: { k: "range", get label() { return RL(); }, num: true, v: (r) => r.upper - r.lower, html: (r) => `<span class="muted">${fmt(r.lower)} – ${fmt(r.upper)}</span>`,
             get xs() { const s = RS(); return [[`${s} 최소`, (r) => r.lower], [`${s} 최대`, (r) => r.upper]]; } },
  };

  // =====================================================================
  // 그래프 (표 보기): 흐름+예상 범위 / 분류 구성 / 지난주→이번 주 / 계획 달성률 히트맵
  // =====================================================================
  const VZ = { act: "#2F6FD0", band: "#8DB3EC", grid: "#EEF0F3", axis: "#C9CED4", ink: "#191F28", sub: "#8B95A1", last: "#B0B8C1" };
  let $tip = null;
  function tip(e, rows) {   // rows: [[값, 이름, 색 또는 null]] — 값이 먼저, 이름은 뒤
    if (!$tip) { $tip = document.createElement("div"); $tip.className = "viz-tip"; document.body.appendChild($tip); }
    if (!e) { $tip.classList.remove("show"); return; }
    $tip.replaceChildren(...rows.map(([v, n, c], i) => {
      const r = document.createElement("div"); r.className = i === 0 && !c ? "t-h" : "t-r";
      if (c) { const k = document.createElement("i"); k.style.background = c; r.appendChild(k); }
      const b = document.createElement("b"); b.textContent = v; r.appendChild(b);
      if (n) { const s = document.createElement("span"); s.textContent = n; r.appendChild(s); }
      return r;
    }));
    const x = Math.min(e.clientX + 14, innerWidth - $tip.offsetWidth - 8), y = Math.max(8, e.clientY - $tip.offsetHeight - 12);
    $tip.style.transform = `translate(${x}px, ${y}px)`; $tip.classList.add("show");
  }
  // 12/22: 지표 계산 설명은 화면 아래 글 대신 제목에 마우스를 올리면 뜨는 툴팁 (data-tip, 줄바꿈은 \n)
  function noteTip(e, text) {
    if (!$tip) { $tip = document.createElement("div"); $tip.className = "viz-tip"; document.body.appendChild($tip); }
    $tip.replaceChildren(...text.split("\n").map((l) => { const d = document.createElement("div"); d.className = "t-note"; d.textContent = l; return d; }));
    const x = Math.min(e.clientX + 14, innerWidth - $tip.offsetWidth - 8), y = Math.max(8, e.clientY - $tip.offsetHeight - 12);
    $tip.style.transform = `translate(${x}px, ${y}px)`; $tip.classList.add("show");
  }
  document.addEventListener("mouseover", (e) => { const t = e.target.closest?.("[data-tip]"); if (t) noteTip(e, t.dataset.tip); });
  document.addEventListener("mousemove", (e) => { const t = e.target.closest?.("[data-tip]"); if (t) noteTip(e, t.dataset.tip); });
  document.addEventListener("mouseout", (e) => { const t = e.target.closest?.("[data-tip]"); if (t && !t.contains(e.relatedTarget)) tip(null); });
  const niceMax = (v) => { const p = Math.pow(10, Math.floor(Math.log10(Math.max(v, 1)))); return [1, 2, 2.5, 5, 10].map((m) => m * p).find((m) => m >= v) || 10 * p; };
  const tick = (v) => (v >= 10000 ? `${+(v / 1000).toFixed(1)}K` : fmt(v));
  // 12/16: 세로축 눈금을 1/2/5 단위로 딱 떨어지게 (예전엔 최댓값 ÷ 4라 18.8K/6,250처럼 나옴). 최댓값이 1만 넘으면 축 전체를 K로
  const niceAxis = (raw, n = 4) => {   // 12/16 교차검증: 눈금 3개만 나오던 값(95/9999)은 한 단계 작은 간격으로, 간격은 1 이상(수량/% 모두 정수 눈금)
    const top = Math.max(raw, 1), r = top / n, p = Math.pow(10, Math.floor(Math.log10(r)));
    const steps = [0.5, 1, 2, 5, 10].map((m) => m * p).filter((s) => s >= 1);
    let i = steps.findIndex((s) => s >= r - 1e-9);
    if (i < 0) i = steps.length - 1;
    while (i > 0 && Math.ceil(top / steps[i] - 1e-9) < n && Math.ceil(top / steps[i - 1] - 1e-9) <= n + 2) i--;
    const step = steps[Math.max(0, i)] || 1, max = Math.ceil(top / step - 1e-9) * step;
    return { max, ticks: Array.from({ length: Math.round(max / step) + 1 }, (_, k) => +(k * step).toFixed(6)) };
  };
  const axTick = (max) => (v) => (max >= 10000 ? (v ? `${+(v / 1000).toFixed(1)}K` : "0") : fmt(v));

  // 12/21: 챗봇 답 그래프. 답에 chart {labels, values, name?}가 있으면 말풍선 안에 작은 선 그래프
  // 색: 분류 하나면 그 분류 색(name이 없으면 답 문장에서 분류 이름을 찾음, 긴 이름 먼저: 냉쫄면류 > 면류), 아니면 파랑
  // 12/22: chart.series(분류 2개)가 있으면 선 2개 + 범례 (두 분류 추이 비교, 모델 연결 담당 chat_sql 1222)
  const chatSeries = (c) => ((c && c.series) || []).filter((s) => s && (s.values || []).length === ((c && c.labels) || []).length);
  function chatChartSVG(c, text) {
    const labels = (c && c.labels) || [], vals = ((c && c.values) || []).map((v) => +v || 0);
    const ss = chatSeries(c);
    if (ss.length >= 2 && labels.length >= 2) return chatChartMulti(labels, ss);
    if (labels.length < 2 || labels.length !== vals.length) return "";
    const g = c.name && GROUP_STYLE[c.name] ? c.name
      : Object.keys(GROUP_STYLE).filter((k) => k !== "기타" && (text || "").includes(k)).sort((a, b) => b.length - a.length)[0];
    const col = g ? gColor(g) : VZ.act;
    const W = 280, H = 140, L = 36, R = 8, T = 12, B = 24, iw = W - L - R, ih = H - T - B, n = vals.length;
    const { max, ticks } = niceAxis(Math.max(...vals) * 1.05, 3), tk = axTick(max);
    const x = (i) => L + (i / (n - 1)) * iw, y = (v) => T + ih - (v / max) * ih;
    const step = Math.max(1, Math.ceil(44 / (iw / (n - 1))));
    const hi = vals.indexOf(Math.max(...vals)), lo = vals.indexOf(Math.min(...vals));
    const d = vals.map((v, i) => `${i ? "L" : "M"}${x(i).toFixed(1)},${y(v).toFixed(1)}`).join("");
    const cw = iw / (n - 1);
    return `<svg class="cb-chart" viewBox="0 0 ${W} ${H}" role="img" aria-label="주별 생산 그래프">
      ${ticks.map((t) => `<line x1="${L}" x2="${W - R}" y1="${y(t)}" y2="${y(t)}" stroke="${VZ.grid}"/><text x="${L - 6}" y="${y(t) + 4}" text-anchor="end" font-size="10" fill="${VZ.sub}">${tk(t)}</text>`).join("")}
      <path d="${d}" fill="none" stroke="${col}" stroke-width="2"/>
      ${vals.map((v, i) => `<circle cx="${x(i)}" cy="${y(v)}" r="${i === hi || i === lo ? 3.5 : 2.5}" fill="${i === hi || i === lo ? col : "#fff"}" stroke="${col}" stroke-width="1.5"/>`).join("")}
      ${labels.map((l, i) => (i % step === 0 || i === n - 1) && !(i !== n - 1 && n - 1 - i < step) ? `<text x="${x(i)}" y="${H - 6}" text-anchor="middle" font-size="10" fill="${VZ.sub}">${esc(l)}</text>` : "").join("")}
      ${vals.map((v, i) => `<rect class="cb-hit" data-i="${i}" x="${x(i) - cw / 2}" y="${T}" width="${cw}" height="${ih}" fill="transparent"/>`).join("")}
    </svg>`;
  }
  function chatChartMulti(labels, ss) {
    const W = 280, H = 156, L = 36, R = 8, T = 26, B = 24, iw = W - L - R, ih = H - T - B, n = labels.length;
    const series = ss.map((s, k) => ({ name: s.name, vals: s.values.map((v) => +v || 0),
      col: GROUP_STYLE[s.name] ? gColor(s.name) : (k ? VZ.sub : VZ.act) }));
    const { max, ticks } = niceAxis(Math.max(1, ...series.flatMap((s) => s.vals)) * 1.05, 3), tk = axTick(max);
    const x = (i) => L + (i / (n - 1)) * iw, y = (v) => T + ih - (v / max) * ih;
    const step = Math.max(1, Math.ceil(44 / (iw / (n - 1)))), cw = iw / (n - 1);
    let lx = L;
    const legend = series.map((s) => { const out = `<line x1="${lx}" x2="${lx + 14}" y1="10" y2="10" stroke="${s.col}" stroke-width="2"/><text x="${lx + 18}" y="14" font-size="10" fill="${VZ.sub}">${esc(s.name)}</text>`; lx += 30 + s.name.length * 11; return out; }).join("");
    return `<svg class="cb-chart" viewBox="0 0 ${W} ${H}" role="img" aria-label="두 분류 주별 생산 그래프">
      ${legend}
      ${ticks.map((t) => `<line x1="${L}" x2="${W - R}" y1="${y(t)}" y2="${y(t)}" stroke="${VZ.grid}"/><text x="${L - 6}" y="${y(t) + 4}" text-anchor="end" font-size="10" fill="${VZ.sub}">${tk(t)}</text>`).join("")}
      ${series.map((s) => `<path d="${s.vals.map((v, i) => `${i ? "L" : "M"}${x(i).toFixed(1)},${y(v).toFixed(1)}`).join("")}" fill="none" stroke="${s.col}" stroke-width="2"/>
        ${s.vals.map((v, i) => `<circle cx="${x(i)}" cy="${y(v)}" r="2.5" fill="#fff" stroke="${s.col}" stroke-width="1.5"/>`).join("")}`).join("")}
      ${labels.map((l, i) => (i % step === 0 || i === n - 1) && !(i !== n - 1 && n - 1 - i < step) ? `<text x="${x(i)}" y="${H - 6}" text-anchor="middle" font-size="10" fill="${VZ.sub}">${esc(l)}</text>` : "").join("")}
      ${labels.map((l, i) => `<rect class="cb-hit" data-i="${i}" x="${x(i) - cw / 2}" y="${T}" width="${cw}" height="${ih}" fill="transparent"/>`).join("")}
    </svg>`;
  }
  // 그래프가 있으면 그래프와 같은 주별 숫자 줄("08.17 주: 1,234")은 접어 두고, 나머지 줄(가장 많은 주 등)만 보임
  function chatBullets(a) {
    const bs = a.bullets || [];
    if (!bs.length) return "";
    const li = (arr) => `<ul>${arr.map((b) => `<li>${esc(b)}</li>`).join("")}</ul>`;
    const labs = new Set(((a.chart && a.chart.labels) || []).map((l) => `${l} 주:`));
    const wk = bs.filter((b) => labs.has(b.split(" ").slice(0, 2).join(" ")));
    if (!a.chart || wk.length < 2) return li(bs);
    const rest = bs.filter((b) => !wk.includes(b));
    return `${rest.length ? li(rest) : ""}<details class="cb-sql"><summary>주별 숫자 보기</summary>${li(wk)}</details>`;
  }
  function bindChatChart(el, c) {
    el.querySelectorAll(".cb-chart .cb-hit").forEach((r) => {
      const i = +r.dataset.i;
      const ss = chatSeries(c);
      r.onmousemove = (e) => tip(e, ss.length >= 2
        ? [[`${c.labels[i]} 주`, null, null], ...ss.map((s) => [fmt(s.values[i]), s.name, null])]
        : [[`${c.labels[i]} 주`, null, null], [fmt(c.values[i]), "생산", null]]);
      r.onmouseleave = () => tip(null);
    });
  }

  // 12/17: 그래프 글자가 그림 밖으로 나가면(맨 끝 날짜 등) 안쪽으로 붙임. 모든 그래프에 자동 적용
  function fitSvgText(svg) {
    const W = svg.viewBox?.baseVal?.width || svg.width?.baseVal?.value; if (!W) return;
    svg.querySelectorAll("text").forEach((t) => {
      let b; try { b = t.getBBox(); } catch (e) { return; }
      if (!b.width) return;
      const setX = (v, anc) => { t.setAttribute("x", v); t.setAttribute("text-anchor", anc); t.querySelectorAll("tspan[x]").forEach((s) => s.setAttribute("x", v)); };
      if (b.x + b.width > W - 1) setX(W - 2, "end");
      else if (b.x < 1) setX(2, "start");
    });
  }
  new MutationObserver((ms) => {
    const svgs = new Set();
    ms.forEach((m) => m.addedNodes.forEach((n) => { if (n.nodeType !== 1) return; if (n.tagName === "svg") svgs.add(n); n.querySelectorAll?.("svg").forEach((x) => svgs.add(x)); }));
    if (svgs.size) requestAnimationFrame(() => svgs.forEach(fitSvgText));
  }).observe(document.body, { childList: true, subtree: true });

  // 1) 실적 흐름 + 앞으로 4주 예상과 범위
  function trendSVG(hist, weeks, W, H = 240, small = false, o = {}) {
    const pts = [...hist.map((h) => ({ w: h.week, v: h.value, past: true })), ...weeks.map((w, i) => ({ w: w.week, v: w.pred, lo: w.lower, hi: w.upper, i, actual: w.actual }))];
    const L = small ? 40 : 52, R = small ? 12 : 20, T = small ? 14 : 22, B = 28, iw = W - L - R, ih = H - T - B;
    const { max, ticks } = niceAxis(Math.max(...pts.map((p) => p.hi ?? p.v)) * 1.05), tk = axTick(max);
    const x = (i) => L + (pts.length === 1 ? iw / 2 : (i / (pts.length - 1)) * iw), y = (v) => T + ih - (v / max) * ih;
    const step = Math.max(1, Math.ceil(44 / (iw / Math.max(1, pts.length - 1))));
    const dense = pts.length > 24;
    const nPast = hist.length;
    const path = (arr) => arr.map((p, j) => `${j ? "L" : "M"}${x(p.idx).toFixed(1)},${y(p.v).toFixed(1)}`).join("");
    const P = pts.map((p, idx) => ({ ...p, idx }));
    const past = P.slice(0, nPast), fut = P.slice(nPast - 1);
    const band = P.slice(nPast);
    const bandD = band.length ? `M${x(band[0].idx)},${y(band[0].hi)}` + band.map((p) => `L${x(p.idx)},${y(p.hi)}`).join("") +
      [...band].reverse().map((p) => `L${x(p.idx)},${y(p.lo)}`).join("") + "Z" : "";
    const xd = x(nPast) - (iw / (pts.length - 1)) / 2;
    const first = P[nPast];
    return `<svg class="trend" viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" role="img" aria-label="지난 ${nPast}주 실적과 앞으로 ${weeks.length}주 예측값">
      ${ticks.map((t) => `<line x1="${L}" x2="${W - R}" y1="${y(t)}" y2="${y(t)}" stroke="${t ? VZ.grid : VZ.axis}" stroke-width="1"/>
        <text x="${L - 8}" y="${y(t) + 4}" text-anchor="end" class="ax">${tk(t)}</text>`).join("")}
      <rect x="${xd}" y="${T}" width="${W - R - xd}" height="${ih}" fill="#F4F7FB"/>
      <text x="${xd + 8}" y="${T + 13}" class="ax strong">${o.futTitle || `앞으로 ${weeks.length}주`}</text>
      ${P.map((p, i) => ((i - nPast) % step !== 0 ? "" : `<text x="${x(i)}" y="${H - 8}" text-anchor="middle" class="ax ${i === nPast ? "strong" : ""}">${i === nPast ? (o.now || "이번 주") : p.w}</text>`)).join("")}
      ${band.length === 1 && band[0].actual != null ? `<rect x="${x(band[0].idx) - 22}" y="${y(band[0].actual)}" width="14" height="${y(0) - y(band[0].actual)}" rx="3" fill="${VZ.act}"/>
        <rect x="${x(band[0].idx) - 22}" y="${y(band[0].v)}" width="14" height="${Math.max(0, y(band[0].actual) - y(band[0].v) - 2)}" rx="3" fill="${VZ.band}"/>` : ""}
      ${band.length === 1 ? `<rect x="${x(band[0].idx) - 6}" y="${y(band[0].hi)}" width="12" height="${Math.max(2, y(band[0].lo) - y(band[0].hi))}" rx="4" fill="${VZ.band}" fill-opacity=".5"/>`
        : `<path d="${bandD}" fill="${VZ.band}" fill-opacity=".32"/>`}
      ${o.bars ? (() => { const bw = Math.max(3, Math.min(22, (iw / Math.max(1, pts.length - 1)) * 0.55));   // 12/17: 막대로 보기
        return P.map((p) => p.past ? `<rect x="${x(p.idx) - bw / 2}" y="${y(p.v)}" width="${bw}" height="${Math.max(0, y(0) - y(p.v))}" fill="${VZ.act}"/>`
          : `<rect x="${x(p.idx) - bw / 2}" y="${y(p.v)}" width="${bw}" height="${Math.max(0, y(0) - y(p.v))}" fill="#fff" stroke="${VZ.act}" stroke-width="1.5" stroke-dasharray="4 3"/>`).join(""); })()
      : `<path d="${path(past)}" fill="none" stroke="${VZ.act}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>
      <path d="${path(fut)}" fill="none" stroke="${VZ.act}" stroke-width="2" stroke-dasharray="5 5" stroke-linecap="round"/>
      ${past.map((p) => `<circle cx="${x(p.idx)}" cy="${y(p.v)}" r="${dense ? 2.5 : 3.5}" fill="${VZ.act}" stroke="#fff" stroke-width="${dense ? 1 : 2}"/>`).join("")}
      ${band.map((p) => `<circle cx="${x(p.idx)}" cy="${y(p.v)}" r="${dense ? 3 : 4.5}" fill="#fff" stroke="${VZ.act}" stroke-width="2"/>`).join("")}`}
      ${first ? `<text x="${Math.min(x(nPast), W - R - 40)}" y="${Math.max(T + 34, y(first.hi) - 10)}" text-anchor="middle" class="lbl-v" paint-order="stroke" stroke="#fff" stroke-width="4">예측값 ${fmt(first.v)}</text>` : ""}
      <line class="xh" x1="0" x2="0" y1="${T}" y2="${T + ih}" stroke="${VZ.ink}" stroke-width="1" opacity="0"/>
      <rect class="hit" x="${L}" y="${T}" width="${iw}" height="${ih}" fill="transparent"/>
    </svg>`;
  }
  function bindTrend(root, hist, weeks, o = {}) {
    const svg = root.querySelector("svg.trend"); if (!svg) return;
    const n = hist.length + weeks.length, xh = svg.querySelector(".xh"), hit = svg.querySelector(".hit");
    const L = +hit.getAttribute("x"), iw = +hit.getAttribute("width"), W = +svg.getAttribute("width");
    const move = (e) => {
      const r = svg.getBoundingClientRect(), px = (e.clientX - r.left) * (W / r.width);
      const i = Math.max(0, Math.min(n - 1, Math.round(((px - L) / iw) * (n - 1))));
      const cx = L + (i / (n - 1)) * iw; xh.setAttribute("x1", cx); xh.setAttribute("x2", cx); xh.setAttribute("opacity", ".25");
      const nm = (p) => p.tip || `${p.week} 주`;
      if (i < hist.length) tip(e, [[nm(hist[i]), ""], [fmt(hist[i].value), "실적", VZ.act]]);
      else { const w = weeks[i - hist.length];
        tip(e, [[w.tip ? nm(w) : (i === hist.length ? "이번 주" : nm(w)), ""], [fmt(w.pred), "예측값", VZ.act],
          [`${fmt(w.lower)} – ${fmt(w.upper)}`, RS(), VZ.band], ...(w.note ? [[w.note, "", null]] : [])]); }
    };
    hit.addEventListener("pointermove", move); hit.addEventListener("pointerleave", () => { tip(null); xh.setAttribute("opacity", "0"); });
  }
  const trendLegend = () => `<div class="lg"><span><i class="ln"></i>실적</span><span><i class="ln dash"></i>예측</span><span><i class="bx"></i>${RL()}</span></div>`;
  function drawTrend(box, hist, weeks, small = false, o = {}) {
    const W = Math.max(280, box.clientWidth);
    let H = small ? 190 : 250;
    box.innerHTML = trendSVG(hist, weeks, W, H, small, o);
    // 12/17: 옆 칸이 더 길어서 패널 아래가 비면 그래프 높이를 늘려 채움
    const panel = !small && box.closest(".grid-viz .panel");
    if (panel) {
      const last = [...panel.children].filter((c) => c.offsetParent && getComputedStyle(c).display !== "none").pop();
      const free = panel.getBoundingClientRect().bottom - last.getBoundingClientRect().bottom - 16;
      if (free > 12) { H = Math.min(H + free, 520); box.innerHTML = trendSVG(hist, weeks, W, H, small, o); }
    }
    bindTrend(box, hist, weeks, o);
  }
  function sumSeries(rows) {
    const hist = rows[0].history.map((h, i) => ({ week: h.week, value: rows.reduce((a, r) => a + r.history[i].value, 0) }));
    const weeks = rows[0].weeks.map((w, i) => ({ week: w.week, pred: rows.reduce((a, r) => a + r.weeks[i].pred, 0),
      lower: rows.reduce((a, r) => a + r.weeks[i].lower, 0), upper: rows.reduce((a, r) => a + r.weeks[i].upper, 0) }));
    return { hist, weeks };
  }

  // 2) 이번 주 예측값 구성 (세로 28px 구간 막대) — 분류 순서 고정
  function segBar(rows, total) {
    const ord = GROUP_ORDER_UI.map((g) => rows.find((r) => r.key === g)).filter((r) => r && r.next > 0);
    return `<div class="segbar" role="img" aria-label="${ord.map((r) => `${r.name} ${fmt(r.next)}`).join(", ")}">${ord.map((r) => {
      const pc = r.next / total * 100, ink = ["떡류"].includes(r.key) ? "#0b0b0b" : "#fff";
      return `<div class="seg-b" data-g="${esc(r.key)}" style="flex:${r.next};background:${gColor(r.key)};color:${ink}">${pc >= 12 ? fmt(r.next) : ""}</div>`; }).join("")}</div>
      <div class="lg">${ord.map((r) => `<span><i class="bx" style="background:${gColor(r.key)}"></i>${esc(r.name)}</span>`).join("")}</div>`;
  }
  function bindSeg(root, rows, total) {
    root.querySelectorAll(".seg-b").forEach((el) => {
      const r = rows.find((x) => x.key === el.dataset.g);
      el.onpointermove = (e) => tip(e, [[r.name, ""], [fmt(r.next), "이번 주 예측값", gColor(r.key)]]);
      el.onpointerleave = () => tip(null);
    });
  }
  // 2-1) 그래프 모양 고르기 (12/17 회사 담당자: 같은 내용을 원으로, 막대로)
  const vizPick = (id, opts) => `<div class="seg sm viz-pick" data-viz="${id}">${opts.map(([v, l]) => `<button data-v="${v}" class="${state.viz[id] === v ? "on" : ""}">${l}</button>`).join("")}</div>`;
  function bindVizPick(root, id, redraw) {
    root.querySelectorAll(`[data-viz="${id}"] button`).forEach((b) => b.onclick = () => {
      state.viz[id] = b.dataset.v; root.querySelectorAll(`[data-viz="${id}"] button`).forEach((x) => x.classList.toggle("on", x === b)); redraw();
    });
  }
  function compViz(rows, total) {
    const ord = GROUP_ORDER_UI.map((g) => rows.find((r) => r.key === g)).filter((r) => r && r.next > 0);
    if (state.viz.comp === "pie") {
      const R = 70, C = 2 * Math.PI * R; let acc = 0;
      const arcs = ord.map((r) => { const len = r.next / total * C, a = `<circle class="seg-b" data-g="${esc(r.key)}" cx="90" cy="90" r="${R}" fill="none" stroke="${gColor(r.key)}" stroke-width="34"
        stroke-dasharray="${len.toFixed(2)} ${(C - len).toFixed(2)}" stroke-dashoffset="${(-acc).toFixed(2)}" transform="rotate(-90 90 90)" style="cursor:pointer"/>`; acc += len; return a; }).join("");
      return `<div class="pie-wrap"><svg width="180" height="180" viewBox="0 0 180 180" role="img" aria-label="이번 주 예측값 구성">${arcs}
        <text x="90" y="86" text-anchor="middle" style="font-size:12px;fill:#2B3443">합계</text><text x="90" y="106" text-anchor="middle" style="font-size:18px;font-weight:800;fill:#1E2633">${fmt(total)}</text></svg>
        <div class="pie-lg">${ord.map((r) => `<span data-g="${esc(r.key)}" style="cursor:pointer"><i style="background:${gColor(r.key)}"></i>${esc(r.name)}<b>${fmt(r.next)}</b></span>`).join("")}</div></div>`;
    }
    if (state.viz.comp === "hbar") {
      const max = Math.max(...ord.map((r) => r.next), 1);
      return `<div class="hbar">${[...ord].sort((a, b) => b.next - a.next).map((r) => `<div class="hbar-r seg-b" data-g="${esc(r.key)}" style="background:none;color:inherit;padding:0;height:auto">
        <span>${esc(r.name)}</span><i style="width:${(r.next / max * 100).toFixed(1)}%;background:${gColor(r.key)}"></i><b>${fmt(r.next)}</b></div>`).join("")}</div>`;
    }
    return segBar(rows, total);
  }

  // 3) 지난주 → 이번 주 예상 (덤벨)
  function dumbbell(rows) {
    const ord = GROUP_ORDER_UI.map((g) => rows.find((r) => r.key === g)).filter(Boolean);
    const max = niceMax(Math.max(...ord.map((r) => Math.max(r.last, r.next))));
    const X = (v) => (v / max) * 100;
    return `<div class="db">${ord.map((r) => { const a = X(r.last), b = X(r.next), lo = Math.min(a, b), hi = Math.max(a, b), down = r.next < r.last;
      return `<div class="db-r" data-g="${esc(r.key)}"><div class="db-n">${dot(r.key)}${esc(r.name)}</div>
        <div class="db-t"><i class="db-l" style="left:${lo}%;width:${hi - lo}%"></i>
          <i class="db-a" style="left:${a}%"></i><i class="db-b" style="left:${b}%"></i>
          <em class="db-v ${down ? "l" : "r"}" style="left:${b}%">${fmt(r.next)}</em></div>
        <div class="db-c">${dq(r.next - r.last)}</div></div>`; }).join("")}
      <div class="lg"><span><i class="dt-a"></i>지난주 생산량</span><span><i class="dt-b"></i>이번 주 예측값</span></div></div>`;
  }
  function bindDumbbell(root, rows) {
    root.querySelectorAll(".db-r").forEach((el) => {
      const r = rows.find((x) => x.key === el.dataset.g);
      el.onpointermove = (e) => tip(e, [[r.name, ""], [fmt(r.last), "지난주 생산량", VZ.last], [fmt(r.next), "이번 주 예측값", VZ.act]]);
      el.onpointerleave = () => tip(null);
    });
  }
  // 4) 계획 달성률 히트맵 (분류 × 주) — 100%가 회색, 모자라면 빨강, 넘치면 파랑 (12/4: 빨강은 부정적이라 모자란 쪽)
  const HEAT = { lo: ["#D33B3C", "#EE8384", "#F6C4C4"], mid: "#EFEFEF", hi: ["#b6d5f8", "#6aabf1", "#2370cd"] };
  function heatColor(v) {
    if (v == null) return ["#F7F8FA", "#B0B8C1"];
    const d = v - 100, a = Math.abs(d);
    if (a <= 5) return [HEAT.mid, "#4E5968"];
    const k = a <= 15 ? 2 : a <= 30 ? 1 : 0;
    const c = d < 0 ? HEAT.lo[k] : HEAT.hi[2 - k];
    return [c, k === 0 ? "#fff" : "#191F28"];
  }
  function heatmap(p) {
    const weeks = p.weeks.slice(-8);
    const rows = [{ key: "전체", name: "전체", weeks }, ...GROUP_ORDER_UI.map((g) => p.groups.find((x) => x.key === g)).filter(Boolean)
      .map((g) => ({ key: g.key, name: g.name, weeks: g.weeks.slice(-8) }))];
    return `<div class="heat" style="grid-template-columns:72px repeat(${weeks.length}, minmax(0,1fr))">
      <div></div>${weeks.map((w) => `<div class="heat-x">${w.week}</div>`).join("")}
      ${rows.map((r) => `<div class="heat-y">${r.key === "전체" ? "<b>전체</b>" : dot(r.key) + esc(r.name)}</div>${weeks.map((w) => {
        const c = r.weeks.find((x) => x.week === w.week) || { plan: 0, result: 0 };
        const v = c.plan ? c.result / c.plan * 100 : null, [bg, ink] = heatColor(v);
        return `<div class="heat-c" tabindex="0" data-r="${esc(r.name)}" data-w="${w.week}" data-p="${c.plan}" data-a="${c.result}" style="background:${bg};color:${ink}">${v == null ? "-" : v.toFixed(0)}</div>`; }).join("")}`).join("")}
      </div>
      <div class="lg heat-lg"><span>계획보다 적게</span>${[...HEAT.lo, HEAT.mid, ...HEAT.hi].map((c) => `<i class="bx sq" style="background:${c}"></i>`).join("")}<span>계획보다 많이</span></div>`;
  }
  // 12/17 보고용 그래프 고르기: 분류별 계획 합계 vs 실적 합계 (가로 막대 두 줄)
  function planPairBars(groups) {
    const rows = GROUP_ORDER_UI.map((g) => groups.find((x) => x.key === g)).filter(Boolean);
    const max = Math.max(1, ...rows.flatMap((r) => [r.plan, r.result]));
    return `<div class="lg"><span><i class="bx" style="background:#B8C4D3"></i>계획 합계</span><span><i class="bx" style="background:${VZ.act}"></i>실적 합계</span></div>
      <div class="pp">${rows.map((r) => `<div class="pp-r" data-k="${esc(r.key)}"><span class="pp-n">${dot(r.key)}${esc(r.name)}</span>
        <div class="pp-b"><i style="width:${(r.plan / max * 100).toFixed(1)}%;background:#B8C4D3"></i><em>${fmt(r.plan)}</em></div>
        <div class="pp-b"><i style="width:${(r.result / max * 100).toFixed(1)}%;background:${VZ.act}"></i><em>${fmt(r.result)}</em></div>
        <span class="pp-h">±10% 안에 든 건 ${r.hit.toFixed(1)}%</span></div>`).join("")}</div>`;
  }
  function weekPairSVG(weeks, W, H = 300) {
    const L = 52, R = 20, T = 16, B = 28, iw = W - L - R, ih = H - T - B;
    const { max, ticks } = niceAxis(Math.max(1, ...weeks.flatMap((w) => [w.plan, w.result])) * 1.05), tk = axTick(max);
    const y = (v) => T + ih - (v / max) * ih, slot = iw / weeks.length, bw = Math.min(26, slot * 0.32);
    return `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" role="img" aria-label="주별 계획과 실적">
      ${ticks.map((t) => `<line x1="${L}" x2="${W - R}" y1="${y(t)}" y2="${y(t)}" stroke="${t ? VZ.grid : VZ.axis}"/><text x="${L - 8}" y="${y(t) + 4}" text-anchor="end" class="ax">${tk(t)}</text>`).join("")}
      ${weeks.map((w, i) => { const cx = L + slot * (i + 0.5);
        return `<rect x="${cx - bw - 1}" y="${y(w.plan)}" width="${bw}" height="${y(0) - y(w.plan)}" fill="#B8C4D3"/>
          <rect x="${cx + 1}" y="${y(w.result)}" width="${bw}" height="${y(0) - y(w.result)}" fill="${VZ.act}"/>
          <rect class="wp-hit" data-i="${i}" x="${cx - slot / 2}" y="${T}" width="${slot}" height="${ih}" fill="transparent"/>
          <text x="${cx}" y="${H - 8}" text-anchor="middle" class="ax">${w.week}</text>`; }).join("")}
    </svg>`;
  }
  function bindWeekPair(box, weeks) {
    box.querySelectorAll(".wp-hit").forEach((el) => { const w = weeks[+el.dataset.i];
      el.onpointermove = (e) => tip(e, [[`${w.week} 주`, ""], [fmt(w.plan), "계획", "#B8C4D3"], [fmt(w.result), "실적", VZ.act], [signed(w.result - w.plan), "차이", null]]);
      el.onpointerleave = () => tip(null); });
  }
  function bindHeat(root) {
    root.querySelectorAll(".heat-c").forEach((el) => {
      const show = (e) => { const p = +el.dataset.p, a = +el.dataset.a;
        tip(e, [[`${el.dataset.r}, ${el.dataset.w} 주`, ""], [p ? `${(a / p * 100).toFixed(0)}%` : "계획 없음", "달성률", null], [fmt(p), "계획", VZ.last], [fmt(a), "실적", VZ.act]]); };
      el.onpointermove = show; el.onpointerleave = () => tip(null);
      el.onfocus = () => { const r = el.getBoundingClientRect(); show({ clientX: r.left + r.width / 2, clientY: r.top }); }; el.onblur = () => tip(null);
      el.onclick = () => { tip(null); openHeatSheet(el.dataset.r, el.dataset.w); };   // 누르면 도넛 + 품목 + 작업지시 (12/4)
      el.onkeydown = (e) => { if (e.key === "Enter") el.onclick(); };
    });
  }
  let resizeT = null;
  const onResize = (fn) => { window.onresize = () => { clearTimeout(resizeT); resizeT = setTimeout(fn, 150); }; };

  // ---------- 생산 현황 (표 보기) ----------
  async function renderHomeDesk() {
    $app.innerHTML = shell(skeleton()); bindShell();
    const [g, it] = await Promise.all([loadForecast("group"), loadForecast("item"), loadExplain()]);
    const lastPlan = g.rows.reduce((a, r) => a + r.last_plan, 0);
    const top = [...g.rows].sort((a, b) => b.next - a.next)[0];
    const share = (r) => (g.next_total ? r.next / g.next_total * 100 : 0);
    const big = it.rows.filter((r) => r.change != null && Math.abs(r.change) >= 30 && Math.max(r.next, r.last) >= 50);
    const view = document.getElementById("view");
    const gCols = [
      { k: "name", label: "분류", v: (r) => r.name, html: (r) => `<div class="cell-g">${media(r.photo, r.key, "mini-ph")}<b>${esc(r.name)}</b></div>`, x: (r) => r.name },
      { ...C.last, label: "지난주", xs: [["지난주 생산량", (r) => r.last]] }, C.next, C.change,
      { ...C.day, label: "일평균", xs: [["일평균(참고)", (r) => perDay(r.next)]] },
    ];
    const bCols = [C.name, C.last, C.next, C.change];
    const tCols = [C.name, C.group, C.last, C.next, C.change, C.day, ...(RI() ? [C.range] : [])];
    const draw = () => {
      const gRows = sortRows("hg", gCols, g.rows, { k: "next", dir: "desc" });
      const bRows = sortRows("hb", bCols, big, { k: "change", dir: "desc" }).slice(0, 8);
      const tRows = sortRows("ht", tCols, it.rows.filter((r) => r.next > 0), { k: "next", dir: "desc" }).slice(0, 10);
      view.innerHTML = `
        ${pageHead("생산 현황", `이번 주 ${weekLabel(g)}`, xlBtn())}
        <div class="kpi-strip rise" style="--i:1">
          <div class="kc hero"><div class="k">이번 주 예측값</div><div class="v num"><span data-count="${g.next_total}">${fmt(g.next_total)}</span>${UNIT}</div><div class="s" data-tip="일평균 = 이번 주 예측값 ÷ 6일(월~토)\n몰아서 만드는 품목이 많아 실제 하루 생산과 다름">일평균(참고) ${fmt(perDay(g.next_total))}</div></div>
          <div class="kc"><div class="k">지난주 생산량</div><div class="v num">${fmt(g.last_total)}</div><div class="s">${g.last_start}(월) 주</div></div>
          <div class="kc"><div class="k" data-tip="이번 주 예측값 − 지난주 생산량">증감</div><div class="v">${dq(g.next_total - g.last_total)}</div></div>
          <div class="kc"><div class="k">지난주 계획 대비 실적</div><div class="v">${lastPlan ? `<span class="delta ${Math.abs(g.last_total / lastPlan - 1) <= .1 ? "flat" : g.last_total > lastPlan ? "ach-over" : "ach-under"}">${signed(g.last_total - lastPlan)}</span>` : "-"}</div><div class="s">계획 ${fmt(lastPlan)} / 실적 ${fmt(g.last_total)}</div></div>
          <div class="kc"><div class="k">예측값 1위 분류</div><div class="v">${esc(top.name)}</div><div class="s">이번 주 예측값 ${fmt(top.next)}</div></div>
        </div>
        <div class="grid-viz">
          <section class="panel rise" style="--i:2"><div class="panel-h"><h2 id="ttl">${GRAIN_T[state.grain]}</h2>
            <div class="tg-wrap">${vizPick("trend", [["line", "선"], ["bar", "막대"]])}<div class="seg sm" id="tgr">${[["day", "일"], ["week", "주"], ["month", "월"]].map(([v, l]) =>
              `<button class="${state.grain === v ? "on" : ""}" data-v="${v}">${l}</button>`).join("")}</div>
            <div class="seg sm" id="tg">${["전체", ...GROUP_ORDER_UI.filter((x) => g.rows.some((r) => r.key === x))].map((x) =>
              `<button class="${state.trendG === x ? "on" : ""}" data-g="${esc(x)}">${x === "전체" ? "전체" : dot(x) + esc(x)}</button>`).join("")}</div></div></div>
            ${trendLegend()}<div class="chart" id="trend"></div><p class="chart-note" id="tnote"></p></section>
          <section class="panel rise" style="--i:3"><div class="panel-h"><h2>이번 주 예측값 구성</h2>${vizPick("comp", [["seg", "막대"], ["pie", "원"], ["hbar", "가로 막대"]])}</div>
            <div id="comp">${compViz(g.rows, g.next_total)}</div>
            <div class="panel-h sub"><h2>분류별 지난주 생산량 및 이번 주 예측</h2></div>${dumbbell(g.rows)}</section>
        </div>
        <div class="grid-2">
          <section class="panel rise" style="--i:4"><div class="panel-h"><h2>분류별</h2></div>${table("hg", gCols, gRows, { k: "next", dir: "desc" })}</section>
          <section class="panel rise" style="--i:5"><div class="panel-h"><h2 data-tip="지난주 생산량 대비 이번 주 예측값이 30% 이상 늘거나 준 품목\n지난주와 이번 주 중 큰 값이 50 이상인 품목만, 변화가 큰 순 8개">지난주 대비 30% 이상 증감한 품목</h2></div>
            ${table("hb", bCols, bRows, { k: "change", dir: "desc" }, { empty: "30% 이상 증감한 품목 없음" })}</section>
        </div>
        <section class="panel rise" style="--i:6"><div class="panel-h"><h2>이번 주 예측값 상위 10개 품목</h2><a href="#/items" class="link">전체 품목 보기 →</a></div>
          ${table("ht", tCols, tRows, { k: "next", dir: "desc" })}</section>
`;
      countUp(view);
      bindTable(view, "hg", { k: "next", dir: "desc" }, draw, openGroupSheet);
      bindTable(view, "hb", { k: "change", dir: "desc" }, draw, openItemSheet);
      bindTable(view, "ht", { k: "next", dir: "desc" }, draw, openItemSheet);
      view.querySelector("#xl").onclick = () => openExport({ title: "분류별 예측값", file: "summary", cols: gCols, rows: gRows, note: `이번 주 ${weekLabel(g)}` });
      const box = view.querySelector("#trend");
      const trend = async () => {
        const k = `${state.trendG}|${state.grain}`;
        if (!state.trendCache[k]) {
          box.style.opacity = ".45";
          state.trendCache[k] = await (await api(`/api/trend?key=${encodeURIComponent(state.trendG)}&grain=${state.grain}`)).json();
          box.style.opacity = "";
        }
        const t = state.trendCache[k];
        view.querySelector("#ttl").textContent = GRAIN_T[state.grain];
        view.querySelector("#tnote").textContent = t.note || "";
        drawTrend(box, t.hist, t.weeks, false, { now: t.grain === "week" ? "이번 주" : t.weeks[0]?.week, futTitle: t.fut_title, month: t.grain === "month", bars: state.viz.trend === "bar" });
      };
      trend(); onResize(trend);
      view.querySelectorAll("#tgr button").forEach((b) => b.onclick = () => { state.grain = b.dataset.v; view.querySelectorAll("#tgr button").forEach((x) => x.classList.toggle("on", x === b)); trend(); });
      view.querySelectorAll("#tg button").forEach((b) => b.onclick = () => { state.trendG = b.dataset.g; view.querySelectorAll("#tg button").forEach((x) => x.classList.toggle("on", x === b)); trend(); });
      const bindComp = () => { bindSeg(view, g.rows, g.next_total);
        view.querySelectorAll("#comp [data-g]").forEach((el) => el.onclick = () => openGroupSheet(el.dataset.g)); };
      bindComp(); bindDumbbell(view, g.rows);
      view.querySelectorAll(".db-r").forEach((el) => el.onclick = () => openGroupSheet(el.dataset.g));
      bindVizPick(view, "comp", () => { view.querySelector("#comp").innerHTML = compViz(g.rows, g.next_total); bindComp(); });
      bindVizPick(view, "trend", trend);
    };
    draw();
  }

  // ---------- 품목 (표 보기) ----------
  async function renderItemsDesk() {
    $app.innerHTML = shell(skeleton()); bindShell();
    const fc = await loadForecast("item");
    const view = document.getElementById("view");
    view.innerHTML = `${pageHead("품목별 예측값", `이번 주 ${weekLabel(fc)}`, xlBtn())}
      ${toolbar(groupNames(), state.filter, state.query, `
        <div class="seg" id="iv"><button data-v="week" class="${state.itemView === "week" ? "on" : ""}">이번 주</button><button data-v="4w" class="${state.itemView === "4w" ? "on" : ""}">4주 예측값</button></div>
        <label class="chk"><input type="checkbox" id="hz" ${state.hideZero ? "checked" : ""}><span class="box">${ICON.check}</span>생산 없는 품목 숨기기</label>`)}
      <section class="panel rise" style="--i:3"><div class="panel-h"><h2 id="cnt"></h2><span id="sum"></span></div><div id="ivn"></div><div id="tb"></div></section>`;
    const weeks = fc.rows[0]?.weeks || [];
    const colsOf = () => state.itemView === "4w"
      ? [C.name, C.group, ...weeks.map((w, i) => ({ k: "w" + i, label: weekName(i, w), num: true, v: (r) => r.weeks[i].pred,
          html: (r) => (i === 0 ? `<b>${fmt(r.weeks[i].pred)}</b>` : fmt(r.weeks[i].pred)), x: (r) => r.weeks[i].pred })),
         { k: "total", label: "4주 합계", num: true, html: (r) => `<b>${fmt(r.total)}</b>` }]
      : [C.name, C.group, C.last, C.next, C.change, C.day, ...(RI() ? [C.range] : [])];
    const def = { k: "next", dir: "desc" };
    let rows = [], cols = [];
    const draw = () => {
      const q = state.query.trim();
      cols = colsOf();
      rows = sortRows("it", cols, fc.rows.filter((r) => (state.filter === "전체" || r.group === state.filter) && matchQ(r, q)
        && (!state.hideZero || r.next > 0 || r.last > 0)).map((r) => ({ ...r, _dim: r.next === 0 })), def);
      view.querySelector("#tb").innerHTML = table("it", cols, rows, def);
      view.querySelector("#cnt").textContent = `${rows.length}개 품목`;
      view.querySelector("#ivn").innerHTML = state.itemView === "4w" ? ITEM_NOTE() : "";
      view.querySelector("#sum").textContent = `이번 주 예측값 합계 ${fmt(rows.reduce((a, r) => a + r.next, 0))} / 지난주 생산량 합계 ${fmt(rows.reduce((a, r) => a + r.last, 0))}`;
      bindTable(view, "it", def, draw, openItemSheet);
    };
    view.querySelector("#q").oninput = (e) => { state.query = e.target.value; draw(); };
    view.querySelectorAll("#gf button").forEach((b) => b.onclick = () => { state.filter = b.dataset.g; view.querySelectorAll("#gf button").forEach((x) => x.classList.toggle("on", x === b)); draw(); });
    view.querySelectorAll("#iv button").forEach((b) => b.onclick = () => { state.itemView = b.dataset.v; view.querySelectorAll("#iv button").forEach((x) => x.classList.toggle("on", x === b)); delete state.sort.it; draw(); });
    view.querySelector("#hz").onchange = (e) => { state.hideZero = e.target.checked; draw(); };
    view.querySelector("#xl").onclick = () => openExport({ title: state.itemView === "4w" ? "품목별 4주 예측값" : "품목별 이번 주 예측값", file: state.itemView === "4w" ? "items_4w" : "items",
      cols, rows, note: `분류: ${state.filter}${state.query ? `, 검색: ${state.query}` : ""}` });
    draw();
  }

  // ---------- 생산 계획: 이번 주 계획 입력 + 예상과 비교 (두 보기 공통) ----------
  async function renderMake() {
    $app.innerHTML = shell(skeleton()); bindShell();
    const [fc] = await Promise.all([loadForecast("item"), loadForecast("group")]);
    if (!state.mine) state.mine = await (await api("/api/myplan")).json();
    const mine = state.mine.values;
    const getP = (r) => (mine[r.key] === undefined ? null : Number(mine[r.key]));
    const diff = (r) => (getP(r) == null ? null : getP(r) - r.next);
    const diffPct = (r) => (getP(r) == null || !r.next ? null : (getP(r) / r.next - 1) * 100);
    const base = fc.rows.filter((r) => r.next > 0 || r.last > 0 || r.last_plan > 0);
    // 12/7 계획 점검 (안건 ⑧, 팀 채택): 큰 4개 분류만, 차이 = |계획 − 모델| ÷ 둘 중 큰 값 > 30%면 "다시 확인해 보세요".
    // 근거: 지난 15주(6/29~10/5 주) 큰 4개 분류에서 표시된 곳 계획 WAPE 19.9% vs 나머지 9.7%. 품목/작은 분류는 숫자만
    if (!["전체", "입력한 품목"].includes(state.makeFilter)) state.makeFilter = "전체";
    await loadExplain();
    const BIG4 = ["면류", "떡볶이", "수제비", "떡류"];
    const groupCheck = () => state.fc.group.rows.map((g) => {
      const its = base.filter((r) => r.group === g.name && r.next > 0);
      const nIn = its.filter((r) => getP(r) != null).length;
      const plan = base.filter((r) => r.group === g.name && getP(r) != null).reduce((a, r) => a + getP(r), 0);
      const full = its.length > 0 && nIn === its.length;
      const gap = full && Math.max(plan, g.next) > 0 ? Math.abs(plan - g.next) / Math.max(plan, g.next) * 100 : null;
      const big = BIG4.includes(g.name);
      return { ...g, plan, nIn, nAll: its.length, full, gap, big, flag: big && gap != null && gap > 30 };
    });
    const whyMini = (g) => {   // 표시된 분류: 모델이 계획보다 높으면 "평소보다 올린 이유", 낮으면 "내린 이유" 상위 2개
      const e = state.explain, x = e && e.available && e.groups[g.key];
      if (!x) return "";
      const up = g.next > g.plan, arr = (up ? x.up : x.down).slice(0, 2);
      if (!arr.length) return "";
      return `<div class="gck-why muted">예측값 ${up ? "상승" : "하락"} 요인: ${arr.map((a) => `${esc(a.label)} (${up ? "▲" : "▼"}${Math.abs(a.pct)}%)`).join(", ")} <small> ${whyWeek(e)}</small></div>`;
    };
    const gckHtml = () => groupCheck().map((g) => {
      const head = `<b>${esc(g.name)}</b>`;
      if (!g.nIn) return `<div class="gck">${head}<span class="muted">계획 아직 없음 / 예측값 ${fmt(g.next)}</span></div>`;
      if (!g.full) return `<div class="gck">${head}<span>계획 ${fmt(g.plan)} <small class="muted">(${g.nAll}개 품목 중 ${g.nIn}개 입력)</small> / 예측값 ${fmt(g.next)}</span><span class="muted">품목 계획을 모두 입력하면 비교</span></div>`;
      const nums = `<span>계획 ${fmt(g.plan)} / 예측값 ${fmt(g.next)} (차이 ${g.gap.toFixed(0)}%)</span>`;
      if (g.flag) return `<div class="gck flag">${head}${nums}<span class="gck-msg">→ 재확인 필요</span>${whyMini(g)}</div>`;
      return `<div class="gck">${head}${nums}<span class="muted">${g.big ? "차이 30% 이하" : "재확인 대상 제외"}</span></div>`;
    }).join("");
    const view = document.getElementById("view");
    // 계획 입력 실수 알림 (12/24 멘토링 가드레일): 그 품목의 지금까지 주간 최대(계획, 실적 중 큰 값)의 2배를 넘으면 물어봄.
    // 근거: 지난 11주 계획 345건 중 4건만 걸리고, 0을 하나 더 붙인 경우는 86%가 걸림. 기록이 없는 품목은 비교하지 않음
    const TOO_BIG = 2;
    const tooBig = (r) => getP(r) != null && r.max_week > 0 && getP(r) > TOO_BIG * r.max_week;
    const times = (r) => { const t = getP(r) / r.max_week; return t >= 10 ? fmt(Math.round(t)) : t.toFixed(1); };
    const diffHtml = (r) => (getP(r) == null ? '<span class="muted">-</span>'
      : `<span class="muted">${signed(diff(r))}${diffPct(r) == null ? "" : ` <small>(${diffPct(r) > 0 ? "+" : ""}${diffPct(r).toFixed(0)}%)</small>`}</span>${
        tooBig(r) ? `<div class="big-msg">주간 최대 ${fmt(r.max_week)}의 ${times(r)}배</div>` : ""}`);
    const askBig = (r, inp) => {   // 다시 입력 = 넣기 전 값으로 되돌림
      const before = inp.dataset.before;
      const sh = openSheet(`<h3>계획 수량 확인</h3><div class="s-sub">${esc(r.name)}의 이번 주 계획이 <b>${fmt(getP(r))}</b>입니다. 지금까지 주간 최대는 ${fmt(r.max_week)}이고, 그 ${times(r)}배입니다. 이대로 저장하겠습니까?</div>
        <div class="two-btn"><button class="btn ghost" id="big-no">다시 입력</button><button class="btn" id="big-yes">이대로 저장</button></div>`, false);
      sh.querySelector(".sheet-close").remove();
      const back = () => {
        if (before === "") delete mine[r.key]; else mine[r.key] = Number(before);
        closeSheet(); draw(); save();
        const again = view.querySelector(`.pin[data-k="${CSS.escape(r.key)}"]`);
        if (again) again.focus();
      };
      $sheetRoot.querySelector("#big-no").onclick = back;
      $sheetRoot.querySelector(".backdrop").onclick = back;   // 바깥을 눌러 닫으면 저장하지 않음
      $sheetRoot.querySelector("#big-yes").onclick = () => { closeSheet(); save(); };
      setTimeout(() => { const b = $sheetRoot.querySelector("#big-no"); if (b) b.focus(); }, 0);
    };
    const cols = [C.name, C.group,
      { k: "last_plan", label: "지난주 계획", num: true, html: (r) => `<span class="muted">${fmt(r.last_plan)}</span>` },
      { k: "last", label: "지난주 실적", num: true, html: (r) => fmt(r.last) },
      { k: "rate", label: "달성률", num: true, v: (r) => (r.last_plan ? r.last / r.last_plan : null), html: (r) => rate(r.last, r.last_plan),
        x: (r) => (r.last_plan ? `${(r.last / r.last_plan * 100).toFixed(0)}%` : "") },
      { k: "next", label: "이번 주 예측값", num: true, html: (r) => `<b>${fmt(r.next)}</b>` },
      { k: "mine", label: "이번 주 계획", num: true, v: getP, cls: "in", x: getP,
        html: (r) => `<input class="pin num${tooBig(r) ? " toobig" : ""}" type="number" min="0" step="1" inputmode="numeric" data-k="${esc(r.key)}" value="${getP(r) ?? ""}" placeholder="${fmt(r.next)}" aria-label="${esc(r.name)} 이번 주 계획">` },
      { k: "diff", label: "계획-예측값 차이", num: true, v: diff, html: diffHtml, cls: "dcell",
        xs: [["계획-예측값 차이", diff], ["차이 %", (r) => (diffPct(r) == null ? "" : `${diffPct(r).toFixed(0)}%`)]] },
    ];
    const def = { k: "next", dir: "desc" };
    view.innerHTML = `${pageHead("이번 주 생산 계획", `${weekLabel(fc)}, 입력하면 자동 저장`,
        `<button class="btn-s ghost" id="fill">빈칸을 예측값으로 채우기</button><button class="btn-s ghost" id="clear">비우기</button>${xlBtn()}`)}
      <div class="kpi-strip k4 rise" style="--i:1" id="msum"></div>
      ${toolbar(groupNames(), state.filter, state.planQuery, `
        <div class="seg" id="mf">${["전체", "입력한 품목"].map((f) => `<button class="${state.makeFilter === f ? "on" : ""}" data-f="${f}">${f}</button>`).join("")}</div>
        <span class="saved muted" id="saved">${state.mine.updated ? `저장됨 ${esc(state.mine.updated.slice(5))}` : "아직 입력 없음"}</span>`)}
      <section class="panel rise" style="--i:2"><div class="panel-h"><h2 data-tip="면류/떡볶이/수제비/떡류는 계획과 예측값 차이 30% 초과 시 재확인 필요\n분류 계획 = 그 분류 품목 계획의 합\n차이 = |계획 − 예측값| ÷ 둘 중 큰 값\n냉쫄면류, 떡국떡은 작은 차이에도 표시가 많아 숫자만 보여 줌">분류별 계획 점검</h2></div><div id="gchk" class="gck-list"></div></section>
      <section class="panel rise" style="--i:3"><div id="tb"></div></section>
      <p class="note">계획 칸이 비어 있으면 회색 숫자(예측값) 표시, Enter를 누르면 다음 줄로, 분류 계획 = 그 분류 품목 계획의 합, 차이 = |계획 − 예측값| ÷ 둘 중 큰 값, 표시는 큰 4개 분류만(냉쫄면류/떡국떡과 품목은 숫자만): 작은 분류/품목은 작은 차이에도 과다 표시됨, 계획 점검의 ±10%는 "계획 정확도" 기준이고, 여기 30%는 "재확인 필요" 분류만 고르는 기준(지난 15주 표시된 곳은 계획 오차가 2배), 표시는 모델 숫자로 바꾸라는 뜻이 아님, 계획은 이 컴퓨터의 PlanCast 서버에 저장</p>`;
    const summary = () => {
      const filled = base.filter((r) => getP(r) != null);
      const planSum = filled.reduce((a, r) => a + getP(r), 0), tgtSum = filled.reduce((a, r) => a + r.next, 0);
      view.querySelector("#msum").innerHTML = `
        <div class="kc"><div class="k">계획 입력 품목</div><div class="v num">${filled.length}<small class="vu">개</small><span class="share"> (${base.filter((r) => r.next > 0).length}개 중)</span></div><div class="meter"><i style="width:${Math.min(100, filled.length / Math.max(1, base.filter((r) => r.next > 0).length) * 100).toFixed(1)}%"></i></div></div>
        <div class="kc"><div class="k" data-tip="계획을 넣은 품목의 계획 합">계획 합계</div><div class="v num">${fmt(planSum)}</div></div>
        <div class="kc"><div class="k" data-tip="계획을 넣은 품목만 골라 더한 이번 주 예측값">계획 입력 품목의 예측값 합계</div><div class="v num">${fmt(tgtSum)}</div><div class="s">계획 − 예측값 ${signed(planSum - tgtSum)} ${filled.length ? chg(pct(planSum, tgtSum)) : ""}</div></div>
        <div class="kc"><div class="k" data-tip="큰 4개 분류(면류/떡볶이/수제비/떡류) 중 계획과 예측값 차이가 30% 넘는 분류 수\n차이 = |계획 − 예측값| ÷ 둘 중 큰 값">재확인 필요 분류</div><div class="v num ${groupCheck().filter((g) => g.flag).length ? "warn" : ""}">${groupCheck().filter((g) => g.flag).length}<small class="vu">개</small></div><div class="s">큰 4개 분류 중</div></div>`;
      view.querySelector("#gchk").innerHTML = gckHtml();
    };
    let rows = [];
    const draw = () => {
      const q = state.planQuery.trim();
      rows = sortRows("mk", cols, base.filter((r) => (state.filter === "전체" || r.group === state.filter) && matchQ(r, q)
        && (state.makeFilter === "전체" || getP(r) != null)), def);
      view.querySelector("#tb").innerHTML = table("mk", cols, rows, def, { empty: state.makeFilter === "전체" ? "해당 품목 없음" : "조건에 맞는 품목 없음" });
      bindTable(view, "mk", def, draw, openItemSheet);
      bindInputs();
      summary();
    };
    let timer = null;
    const save = () => {
      clearTimeout(timer);
      view.querySelector("#saved").textContent = "저장 중…";
      timer = setTimeout(async () => {
        try {
          state.mine = await (await api("/api/myplan", { method: "PUT", body: JSON.stringify({ values: mine }) })).json();
          Object.keys(mine).forEach((k) => { if (!(k in state.mine.values)) delete mine[k]; });
          view.querySelector("#saved").textContent = `저장됨 ${state.mine.updated.slice(5)}`;
        } catch (err) { if (err.message !== "login") { view.querySelector("#saved").textContent = "저장하지 못했습니다."; toast(err.message); } }
      }, 500);
    };
    function bindInputs() {
      const ins = [...view.querySelectorAll(".pin")];
      ins.forEach((inp, i) => {
        inp.oninput = () => {
          const k = inp.dataset.k, v = inp.value.trim();
          if (v === "" || Number(v) < 0) delete mine[k]; else mine[k] = Math.round(Number(v));
          const r = base.find((x) => x.key === k);
          inp.closest("tr").querySelector(".dcell").innerHTML = diffHtml(r);
          inp.classList.toggle("toobig", tooBig(r));
          summary();
          if (tooBig(r)) { clearTimeout(timer); view.querySelector("#saved").textContent = "수량 확인 필요"; } else save();   // 확인 전에는 저장하지 않음
        };
        inp.onchange = () => { const r = base.find((x) => x.key === inp.dataset.k); if (tooBig(r)) askBig(r, inp); };
        inp.onkeydown = (e) => { if (e.key === "Enter") { e.preventDefault(); (ins[i + (e.shiftKey ? -1 : 1)] || inp).focus(); } };
        inp.onfocus = () => { inp.dataset.before = inp.value; inp.select(); };
      });
    }
    view.querySelector("#q").oninput = (e) => { state.planQuery = e.target.value; draw(); };
    view.querySelectorAll("#gf button").forEach((b) => b.onclick = () => { state.filter = b.dataset.g; view.querySelectorAll("#gf button").forEach((x) => x.classList.toggle("on", x === b)); draw(); });
    view.querySelectorAll("#mf button").forEach((b) => b.onclick = () => { state.makeFilter = b.dataset.f; view.querySelectorAll("#mf button").forEach((x) => x.classList.toggle("on", x === b)); draw(); });
    view.querySelector("#fill").onclick = () => { let n = 0; rows.forEach((r) => { if (getP(r) == null && r.next > 0) { mine[r.key] = r.next; n++; } }); draw(); save(); toast(`${n}개 품목을 예측값으로 채웠습니다.`); };
    view.querySelector("#clear").onclick = () => {
      const n = rows.filter((r) => getP(r) != null).length;
      if (!n) return toast("비울 계획이 없습니다.");
      openSheet(`<h3>계획 ${n}개 비우기</h3><div class="s-sub">현재 표에 보이는 품목의 이번 주 계획만 삭제합니다.</div>
        <div class="two-btn"><button class="btn ghost" id="no">취소</button><button class="btn danger" id="yes">비우기</button></div>`, false).querySelector(".sheet-close").remove();
      $sheetRoot.querySelector("#no").onclick = closeSheet;
      $sheetRoot.querySelector("#yes").onclick = () => { rows.forEach((r) => delete mine[r.key]); closeSheet(); draw(); save(); toast(`계획 ${n}개를 비웠습니다.`); };
    };
    view.querySelector("#xl").onclick = () => openExport({ title: "이번 주 계획 vs 예측값", file: "plan_vs_target", cols, rows, note: `${weekLabel(fc)}, 분류: ${state.filter}, ${state.makeFilter}` });
    draw();
    drawPlanHistory(view);
  }

  // ---------- 계획 기록 (12/16): 주마다 넣은 계획, 그때 모델 예상, 나중에 들어온 실적 ----------
  async function drawPlanHistory(view) {
    const box = document.createElement("section");
    box.className = "panel rise"; box.style.setProperty("--i", 4);
    view.appendChild(box);
    let h;
    try { h = await (await api("/api/plan_history")).json(); } catch (err) { if (err.message !== "login") box.remove(); return; }
    const s = h.summary;
    const rows = [];
    h.weeks.forEach((w) => w.groups.forEach((g) => rows.push({ ...g, week: w.label, done: w.done })));
    const pc = (v) => (v == null ? '<span class="muted">-</span>' : `${v.toFixed(1)}%`);
    const body = rows.length ? rows.map((r) => `<tr class="${r.flag ? "flag-row" : ""}">
        <td>${esc(r.week)} 주</td><td><b>${esc(r.group)}</b></td>
        <td class="r num">${fmt(r.plan)}${r.complete ? "" : ` <small class="muted">(${r.n_need}개 중 ${r.n_in}개)</small>`}</td>
        <td class="r num">${r.model == null ? "-" : fmt(r.model)}</td>
        <td class="r num">${r.actual == null ? '<span class="muted">실적 대기</span>' : fmt(r.actual)}</td>
        <td class="r num">${pc(r.plan_err)}</td><td class="r num">${pc(r.model_err)}</td>
        <td>${r.closer ? esc(r.closer) : '<span class="muted">-</span>'}</td>
        <td>${r.flag ? '<span class="gck-msg">재확인 필요</span>' : '<span class="muted">-</span>'}</td></tr>`).join("")
      : `<tr><td colspan="9" class="empty">저장된 계획 없음. 계획 입력 후 해당 주 실적이 반영되면 비교 가능</td></tr>`;
    const sum = s.n ? `주요 4개 분류 총 ${s.n}건 / 재확인 필요 ${s.n_flag}건, 계획 WAPE (재확인 필요 ${s.flag_err == null ? "-" : s.flag_err + "%"} / 그 외 ${s.rest_err == null ? "-" : s.rest_err + "%"})`
      : "실적이 들어온 주 없음. 데이터 넣기에서 그 주 MES 파일을 넣으면 비교함";
    box.innerHTML = `<div class="panel-h"><h2 data-tip="입력한 계획 = 그 분류 품목 계획의 합 (괄호는 입력한 품목 수, 다 입력하지 않으면 WAPE 비교 안 함)\n저장 당시 예측값 = 계획을 저장할 때의 1주 앞 예측값\nWAPE = |숫자 − 실적| ÷ 실적\n재확인 필요 = 큰 4개 분류에서 계획과 예측값 차이 30% 초과">계획 기록</h2><span>${sum}</span></div>
      <div class="dt-wrap"><table class="dt"><thead><tr><th>주</th><th>분류</th><th class="r">입력한 계획</th><th class="r">저장 당시 예측값</th><th class="r">실적</th>
      <th class="r">계획 WAPE</th><th class="r">예측값 WAPE</th><th>실적에 가까운 값</th><th>점검</th></tr></thead><tbody>${body}</tbody></table></div>
      <p class="note">넣은 계획 = 그 분류 품목 계획의 합 (괄호는 예측값이 있는 품목 중 넣은 수, 다 넣지 않으면 오차 비교 안 함), 그때 예측값 = 계획을 저장할 때의 1주 앞 예상, 오차 = |숫자 − 실적| ÷ 실적, 재확인 표시 = 큰 4개 분류에서 계획과 모델 차이 30% 초과</p>`;
  }

  // ---------- 데이터 넣기 (12/16) ----------
  function resetDataState() {   // 새 데이터를 넣으면 화면에 저장해 둔 숫자를 모두 다시 받음
    state.fc = {}; state.plan = null; state.mine = null; state.explain = undefined; state.trendCache = {}; state.bounds = null;
  }
  async function refreshMe() {
    try { const me = await (await api("/api/me")).json(); state.base = me.base_week || ""; state.period = me.period || ""; state.range = me.range || null; } catch { /* 무시 */ }
  }
  async function renderData() {
    $app.innerHTML = shell(skeleton()); bindShell();
    const st = await (await api("/api/data/status")).json();
    const view = document.getElementById("view");
    const hist = st.history.length ? st.history.map((r) => `<tr><td class="num">${esc(r.at.slice(5))}</td><td>${esc(r.label)}</td><td>${esc(r.name)}</td>
        <td>${r.notes.map(esc).join("<br>")}</td><td class="num">${esc((r.base_week || "").slice(5).replace("-", "."))} 주</td></tr>`).join("")
      : `<tr><td colspan="5" class="empty">아직 넣은 파일 없음</td></tr>`;
    const hol = st.holidays_ahead.length ? st.holidays_ahead.map((h) => `${esc(h.date)} ${esc(h.name)}`).join(", ")
      : `다음 8주 공휴일 없음 (공휴일 표는 ${esc(st.holiday_last)}까지)`;
    view.innerHTML = `${pageHead("데이터 넣기", `MES, 검색량, 공휴일 파일`,
        st.live ? `<button class="btn-s ghost" id="reset">원래 데이터로 되돌리기</button>` : "")}
      <div class="kpi-strip k4 rise" style="--i:1">
        <div class="kc"><div class="k">지금 데이터</div><div class="v num v-sm">${esc(st.period)}</div><div class="s">${st.live ? "넣은 데이터 포함" : "제공 데이터 그대로"}</div></div>
        <div class="kc"><div class="k" data-tip="기준 주 = 마지막 집계 주의 다음 주\n마지막 주가 토요일까지 차지 않으면 그 주는 예측에 안 씀">기준 주</div><div class="v num v-sm">${esc(st.base_week.slice(5).replace("-", "."))} 주</div></div>
        <div class="kc"><div class="k">마지막 반영</div><div class="v num v-sm">${st.built_at ? esc(st.built_at.slice(5)) : "-"}</div><div class="s">${st.data_end ? `MES 마지막 기록 ${esc(st.data_end.slice(5).replace("-", "."))}` : "반영 기록 없음"}</div></div>
        <div class="kc"><div class="k">앞으로 공휴일</div><div class="v v-xs">${hol}</div></div>
      </div>
      <section class="panel rise" style="--i:2"><div class="panel-h"><h2>파일 올리기</h2><span>엑셀(.xlsx), CSV 지원. 파일 종류 자동 인식</span></div>
        <label class="drop" id="drop"><input type="file" id="file" accept=".xlsx,.csv" hidden>
          <b>파일을 끌어다 놓거나 눌러서 고르기</b><span class="muted">파일 내용 확인 후 [반영]을 누르면 데이터 갱신</span></label>
        <div id="stage"></div>
        <ul class="data-kinds">
          <li><b>MES 엑셀</b>, '생산계획'/'생산결과' 시트가 있는 MES 내보내기 파일 (품목정보/원료 시트는 있으면 같이). 파일에 든 기간(처음 날 ~ 마지막 날)의 기존 기록을 새 것으로 바꿈 → 매주 월요일 지난주 파일을 넣거나, 전체 기간 파일을 다시 넣어도 됨</li>
          <li><b>검색량 엑셀</b>, 네이버 데이터랩 검색어 트렌드 '일간' 엑셀 (냉면/쫄면/떡볶이/수제비/떡국을 한 번에). 데이터랩은 받은 기간 안에서 최댓값을 100으로 다시 맞춰서 2026.05.25 이전부터 지금까지 한 번에 받은 파일만 받음. 안 넣으면 마지막 값으로 채움</li>
          <li><b>공휴일 표</b>, date(날짜)/holiday_name(공휴일명) 칸이 있는 CSV/엑셀. 앞으로 공휴일을 넣으면 예측의 공휴일 수에 반영</li>
        </ul></section>
      <section class="panel rise" style="--i:3"><div class="panel-h"><h2>반영 기록</h2><span>최근 20건</span></div>
        <div class="dt-wrap"><table class="dt"><thead><tr><th>반영 시각</th><th>종류</th><th>파일</th><th>내용</th><th>기준 주</th></tr></thead><tbody>${hist}</tbody></table></div></section>
      <p class="note">전처리 규칙은 팀 코드 그대로 (실적 날짜 = 작업지시 계획 날짜, 이상치 2건 수정, 완제품만), 마지막 주가 토요일까지 차지 않으면 그 주는 예측에 안 씀, 반영 뒤 팀 모델 예측을 뒤에서 다시 계산 (1~2분, 그동안 첫 화면이 느릴 수 있음), 예측 점검/몇 주 앞 표는 팀이 평가한 6/29~10/5 주 결과 그대로</p>`;
    const stageBox = view.querySelector("#stage"), input = view.querySelector("#file"), drop = view.querySelector("#drop");
    const yes = (p) => ((p.odd || []).length ? "확인했음, 반영" : "반영");
    // 이상값 알림 (12/24 멘토링 가드레일): 막지 않고 보여 주기만 함. 기준은 updater.find_odd
    const oddHtml = (odd) => (!odd.length ? "" : `<div class="odd"><b>평소와 다른 수량 ${odd.length}건, 반영 전 확인 필요</b>
      <div class="dt-wrap"><table class="dt"><thead><tr><th>날짜</th><th>구분</th><th>품목</th><th class="num">파일 수량</th><th class="num">이전 하루 최대</th><th class="num">배수</th></tr></thead><tbody>${
        odd.slice(0, 20).map((o) => `<tr><td class="num">${esc(o.date)}</td><td>${esc(o.kind)}</td><td>${esc(o.item)} <small class="muted">${esc(o.code)}</small></td><td class="num"><b>${fmt(o.qty)}</b></td><td class="num">${o.max == null ? "-" : fmt(o.max)}</td><td class="num">${o.times == null ? "0보다 작음" : `${o.times}배`}</td></tr>`).join("")
      }</tbody></table></div>${odd.length > 20 ? `<div class="muted">그 밖에 ${odd.length - 20}건 더 있음</div>` : ""}
      <div>입력 실수면 취소하고 MES 파일을 고친 뒤 다시 올리기</div></div>`);
    const send = (file) => {
      if (!file) return;
      const rd = new FileReader();
      stageBox.innerHTML = `<div class="stage-card muted">파일 확인 중…</div>`;
      rd.onload = async () => {
        try {
          const p = await (await api("/api/data/stage", { method: "POST", body: JSON.stringify({ name: file.name, data: rd.result }) })).json();
          stageBox.innerHTML = `<div class="stage-card"><div><b>${esc(p.label)}</b> <span class="muted"> ${esc(p.name)}</span></div>
            <ul>${p.lines.map((l) => `<li>${esc(l)}</li>`).join("")}</ul>${oddHtml(p.odd || [])}
            <div class="two-btn"><button class="btn ghost" id="st-no">취소</button><button class="btn" id="st-yes">${yes(p)}</button></div></div>`;
          stageBox.querySelector("#st-no").onclick = () => { stageBox.innerHTML = ""; input.value = ""; };
          stageBox.querySelector("#st-yes").onclick = async (e) => {
            e.target.disabled = true; e.target.textContent = "반영 중…";
            try {
              const rec = await (await api("/api/data/apply", { method: "POST", body: JSON.stringify({ id: p.id }) })).json();
              resetDataState(); await refreshMe();
              toast(`반영했습니다. 기준 주는 ${rec.base_week.slice(5).replace("-", ".")} 주이고, 예측을 다시 계산하고 있습니다.`);
              renderData();
            } catch (err) { if (err.message !== "login") { e.target.disabled = false; e.target.textContent = yes(p); toast(err.message); } }
          };
        } catch (err) { if (err.message !== "login") stageBox.innerHTML = `<div class="stage-card err">${esc(err.message)}</div>`; }
      };
      rd.readAsDataURL(file);
    };
    input.onchange = () => send(input.files[0]);
    drop.ondragover = (e) => { e.preventDefault(); drop.classList.add("over"); };
    drop.ondragleave = () => drop.classList.remove("over");
    drop.ondrop = (e) => { e.preventDefault(); drop.classList.remove("over"); send(e.dataTransfer.files[0]); };
    const rs = view.querySelector("#reset");
    if (rs) rs.onclick = () => {
      openSheet(`<h3>원래 데이터로 되돌리기</h3><div class="s-sub">처음 받은 데이터(6/1~10/11)로 돌아갑니다. 넣은 파일은 지우지 않고 따로 보관합니다.</div>
        <div class="two-btn"><button class="btn ghost" id="no">취소</button><button class="btn danger" id="yes">되돌리기</button></div>`, false).querySelector(".sheet-close").remove();
      $sheetRoot.querySelector("#no").onclick = closeSheet;
      $sheetRoot.querySelector("#yes").onclick = async () => {
        closeSheet();
        try { await api("/api/data/reset", { method: "POST" }); resetDataState(); await refreshMe(); toast("원래 데이터로 되돌렸습니다. 예측을 다시 계산하고 있습니다."); renderData(); }
        catch (err) { if (err.message !== "login") toast(err.message); }
      };
    };
  }

  // ---------- 계획 점검 (표 보기) ----------
  async function renderPlanDesk() {
    $app.innerHTML = shell(skeleton()); bindShell();
    if (!state.plan) state.plan = await (await api("/api/plan")).json();
    const p = state.plan, view = document.getElementById("view");
    const hitHtml = (r) => `<div class="share-cell"><span class="sbar ${r.hit >= 50 ? "" : "low"}"><i style="width:${r.hit}%"></i></span>${r.hit.toFixed(1)}%</div>`;   // 12/17: % 대신 건수, 12/21 Codex: 기준은 실적이 계획의 ±10% 안
    const dHtml = (r) => (r.diff == null ? "-" : `<span class="delta ${Math.abs(r.diff) <= 10 ? "flat" : r.diff > 0 ? "ach-over" : "ach-under"}">${r.diff > 0 ? "+" : ""}${r.diff.toFixed(1)}%</span>`);
    const common = [
      { k: "hit", label: "±10% 안에 든 건", num: true, html: hitHtml, x: (r) => `${r.hit.toFixed(1)}%` },
      { k: "plan", label: "계획 합계", num: true, html: (r) => fmt(r.plan) },
      { k: "result", label: "실적 합계", num: true, html: (r) => fmt(r.result) },
      { k: "diff", label: "합계 차이", num: true, v: (r) => r.result - r.plan, html: (r) => (r.diff == null ? "-" : `<span class="delta ${Math.abs(r.diff) <= 10 ? "flat" : r.diff > 0 ? "ach-over" : "ach-under"}">${signed(r.result - r.plan)}</span>`), x: (r) => r.result - r.plan },
    ];
    const gCols = [{ k: "name", label: "분류", v: (r) => r.name, html: (r) => `<div class="cell-g">${media(r.photo, r.key, "mini-ph")}<b>${esc(r.name)}</b></div>`, x: (r) => r.name }, ...common];
    const iCols = [C.name, C.group, ...common, { k: "days", label: "기록 일수", num: true, html: (r) => fmt(r.days) }];
    let q = "";
    const draw = () => {
      const iRows = sortRows("pi", iCols, p.items.filter((r) => matchQ(r, q.trim())), { k: "hit", dir: "asc" });
      view.innerHTML = `${pageHead("기존 생산계획 점검", `${esc(p.period)}, 완제품`, xlBtn())}
        <div class="kpi-strip k4 rise" style="--i:1">
          <div class="kc hero"><div class="k" data-tip="품목과 날짜 한 쌍을 1건으로 세서, 실적이 계획의 ±10% 안에 든 건의 비율\n|실적 − 계획| ≤ 계획 × 10%\n완제품, 실적 날짜는 작업지시 계획 날짜 기준">계획 대비 오차 ±10% 이내</div><div class="v num">${p.hit.toFixed(1)}<small class="vu">%</small></div><div class="s">${fmt(p.n)}건 중 ${fmt(p.n_hit)}건</div></div>
          <div class="kc"><div class="k" data-tip="완제품, 같은 기간의 합계로 비교">실적 합계 − 계획 합계</div><div class="v num">${signed(p.result_sum - p.plan_sum)}<small class="vu">BOX</small></div><div class="s">계획 ${fmt(p.plan_sum)} / 실적 ${fmt(p.result_sum)}</div></div>
          <div class="kc"><div class="k" data-tip="품목과 날짜 한 쌍을 1건으로 셈\n계획은 있는데 생산 기록이 없는 건">생산 실적 없는 계획 건수</div><div class="v num">${fmt(p.plan_only)}<small class="vu">건</small></div><div class="s">생산 실적 미등록</div></div>
          <div class="kc"><div class="k" data-tip="품목과 날짜 한 쌍을 1건으로 셈\n계획 없이 생산 기록만 있는 건">계획 없이 생산</div><div class="v num">${fmt(p.result_only)}<small class="vu">건</small></div><div class="s">계획 미등록</div></div>
        </div>
        <div class="grid-2">
          <section class="panel rise" style="--i:2"><div class="panel-h"><h2>분류별 정확도</h2>${vizPick("pg", [["table", "표"], ["bar", "막대"]])}</div>
            ${state.viz.pg === "bar" ? planPairBars(p.groups) : table("pg", gCols, sortRows("pg", gCols, p.groups, { k: "hit", dir: "asc" }), { k: "hit", dir: "asc" })}</section>
          <section class="panel rise" style="--i:3"><div class="panel-h"><h2 data-tip="달성률 = 그 주 실적 ÷ 계획 × 100\n달성률 95~105%는 회색 표시\n칸 선택 시 품목별 실적과 작업지시 확인">주별 계획 달성률</h2>${vizPick("heat", [["heat", "히트맵"], ["bar", "막대"]])}</div>
            ${state.viz.heat === "bar" ? `<div class="lg"><span><i class="bx" style="background:#B8C4D3"></i>계획</span><span><i class="bx" style="background:${VZ.act}"></i>실적</span></div><div class="chart" id="hbar"></div>` : heatmap(p)}</section>
        </div>
        <section class="panel rise" style="--i:4"><div class="panel-h"><h2>품목별 정확도</h2>
          <label class="search sm inline">${ICON.search}<input id="pq" placeholder="품목 검색" value="${esc(q)}"></label></div>
          ${table("pi", iCols, iRows, { k: "hit", dir: "asc" })}</section>`;
      countUp(view);
      bindHeat(view);
      const hb = view.querySelector("#hbar"); if (hb) { hb.innerHTML = weekPairSVG(p.weeks.slice(-8), Math.max(280, hb.clientWidth)); bindWeekPair(hb, p.weeks.slice(-8)); }
      bindVizPick(view, "pg", draw); bindVizPick(view, "heat", draw);
      view.querySelectorAll(".pp-r").forEach((el) => el.onclick = () => openPlanSheet("g", el.dataset.k));
      bindTable(view, "pg", { k: "hit", dir: "asc" }, draw, (k) => openPlanSheet("g", k));
      bindTable(view, "pi", { k: "hit", dir: "asc" }, draw, (k) => openPlanSheet("i", k));
      const pq = view.querySelector("#pq");
      pq.oninput = (e) => { q = e.target.value; const pos = pq.selectionStart; draw(); const n = view.querySelector("#pq"); n.focus(); n.setSelectionRange(pos, pos); };
      view.querySelector("#xl").onclick = () => openExport({ title: "품목별 계획 정확도", file: "plan_check", cols: iCols, rows: iRows, note: q ? `검색: ${q}` : "" });
    };
    draw();
  }

  // =====================================================================
  // 현장 (12/4, 주간): 주 달성률, 요일별 누적, 6/1부터 누적, 히트맵 상세, 설비 현황(예시)
  // 실제 숫자 = 작업지시 표(계획 날짜 기준), 설비 = UI 시연용 예시 데이터
  // =====================================================================
  const rateCol = (v) => (v == null ? "#B0B8C1" : Math.abs(v - 100) <= 5 ? VZ.act : v < 100 ? "#D33B3C" : "#2370cd");   // 모자라면 빨강, 넘치면 파랑 (12/4)
  function donut(v, size = 132, stroke = 14, label = "달성률") {   // 숫자 하나를 크게 보여 줄 때만 (계획 대비 실적 %)
    const r = (size - stroke) / 2, C = 2 * Math.PI * r, f = v == null ? 0 : Math.min(v, 100) / 100;
    return `<div class="dn" style="width:${size}px;height:${size}px"><svg width="${size}" height="${size}" role="img" aria-label="${label} ${v == null ? "-" : v + "%"}">
      <circle cx="${size / 2}" cy="${size / 2}" r="${r}" fill="none" stroke="#EEF0F3" stroke-width="${stroke}"/>
      <circle cx="${size / 2}" cy="${size / 2}" r="${r}" fill="none" stroke="${rateCol(v)}" stroke-width="${stroke}" stroke-linecap="round"
        stroke-dasharray="${C}" stroke-dashoffset="${C * (1 - f)}" transform="rotate(-90 ${size / 2} ${size / 2})"/></svg>
      <div class="dn-t"><b class="num" style="font-size:${Math.max(13, size / 5.2)}px">${v == null ? "-" : v.toFixed(0) + "%"}</b>${size >= 100 ? `<small>${label}</small>` : ""}</div></div>`;
  }
  const stBadge = (r) => `<span class="st-b st-${r.status}">${esc(r.status_ko)}</span>`;
  const woCols = [
    { k: "workorder", label: "작업지시번호", hm: true, html: (r) => `<span class="num">${esc(r.workorder)}</span>`, x: (r) => r.workorder },
    { k: "name", label: "품목", v: (r) => r.name, html: (r) => nameCell({ ...r, key: r.item }), xs: [["품목코드", (r) => r.item], ["품목", (r) => r.name]] },
    { k: "plan", label: "계획", num: true, html: (r) => fmt(r.plan) },
    { k: "result", label: "실적", num: true, html: (r) => `<b>${fmt(r.result)}</b>` },
    { k: "remain", label: "잔여", num: true, hm: true, html: (r) => (r.remain ? fmt(r.remain) : '<span class="muted">0</span>') },
    { k: "rate", label: "달성률", num: true, html: (r) => rate(r.result, r.plan), x: (r) => (r.rate == null ? "" : `${r.rate.toFixed(0)}%`) },
    { k: "status", label: "상태", v: (r) => r.status_ko, html: stBadge, x: (r) => r.status_ko },
  ];
  const woIssueCols = [{ k: "date", label: "계획 날짜", w: "84px" }, ...woCols];

  async function openHeatSheet(group, week) {
    let d;
    try { d = await (await api(`/api/heat_detail?group=${encodeURIComponent(group)}&week=${encodeURIComponent(week)}`)).json(); }
    catch (err) { if (err.message !== "login") toast(err.message); return; }
    if (!d.available) return toast("작업지시 파일이 없습니다. 전처리 폴더를 확인해 주세요.");
    const items = d.items.slice(0, 12);
    const sh = openSheet(`<h3>${group === "전체" ? "전체" : dot(group) + esc(group)}, ${esc(d.label)}</h3>
      <div class="s-sub">완제품, 작업지시 계획 날짜 기준</div>
      <div class="fl-hero">${donut(d.rate, 132, 14)}
        <div class="fl-kv"><div><span>계획</span><b class="num">${fmt(d.plan)}</b></div><div><span>실적</span><b class="num">${fmt(d.result)}</b></div>
          <div><span>작업지시</span><b class="num">${d.n}건</b></div><div><span>생산 지연, 실적 없음</span><b class="num">${d.n_late}, ${d.n_none}</b></div></div></div>
      <div class="section-title" style="margin-top:18px"><h2 style="font-size:16px">품목별 달성률</h2><span>${d.items.length}개${d.items.length > 12 ? ", 큰 순 12개" : ""}</span></div>
      <div class="fl-minis">${items.map((r) => `<div class="fl-mini">${donut(r.rate, 64, 8)}<div class="fl-mini-n" title="${esc(r.name)}">${esc(r.name)}</div>
        <div class="muted num">실적 ${fmt(r.result)} / 계획 ${fmt(r.plan)}</div>${stopChip(r)}</div>`).join("") || '<div class="empty">작업지시 없음</div>'}</div>
      <div class="section-title" style="margin-top:18px"><h2 style="font-size:16px">생산 지연 또는 실적이 없는 작업지시</h2><span>${d.issues.length}건</span></div>
      ${d.issues.length ? table("hdi", woIssueCols, d.issues, null, { click: false }) : '<div class="empty">모두 당일 생산</div>'}
      <p class="muted" style="font-size:12.5px;margin-top:12px">달성률 95~105% 초록, 95% 미만 빨강, 105% 초과 파랑</p>`);
    return sh;
  }

  function weekSVG(days, W, H = 220) {   // 요일별 누적 실적(실선) vs 누적 계획(점선). 아직 기록 없는 날은 선이 끊김
    const L = 52, R = 22, T = 16, B = 40, iw = W - L - R, ih = H - T - B, n = days.length;
    const vals = days.flatMap((d) => [d.cum_plan, d.cum_result]).filter((v) => v != null);
    const { max, ticks } = niceAxis(Math.max(1, ...vals) * 1.08, 3), tk = axTick(max), x = (i) => L + (i / (n - 1)) * iw, y = (v) => T + ih - (v / max) * ih;
    const line = (k) => days.map((d, i) => (d[k] == null ? "" : `${i && days[i - 1][k] != null ? "L" : "M"}${x(i).toFixed(1)},${y(d[k]).toFixed(1)}`)).join("");
    return `<svg class="q-svg" viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" role="img" aria-label="요일별 누적 실적과 계획">
      ${ticks.map((v) => `<line x1="${L}" x2="${W - R}" y1="${y(v)}" y2="${y(v)}" stroke="${v ? VZ.grid : VZ.axis}"/><text x="${L - 8}" y="${y(v) + 4}" text-anchor="end" class="ax">${tk(v)}</text>`).join("")}
      ${days.map((d, i) => `<text x="${x(i)}" y="${H - 20}" text-anchor="middle" class="ax ${d.cum_result == null ? "" : "strong"}">${d.day}<tspan x="${x(i)}" dy="13" class="ax">${d.date}</tspan></text>`).join("")}
      <path d="${line("cum_plan")}" fill="none" stroke="${VZ.sub}" stroke-width="2" stroke-dasharray="5 5"/>
      <path d="${line("cum_result")}" fill="none" stroke="${VZ.act}" stroke-width="2.5" stroke-linejoin="round"/>
      ${days.map((d, i) => (d.cum_result == null ? "" : `<circle class="fl-pt" data-i="${i}" cx="${x(i)}" cy="${y(d.cum_result)}" r="4.5" fill="${VZ.act}" stroke="#fff" stroke-width="2"/>`)).join("")}
      <rect class="hit" x="${L}" y="${T}" width="${iw}" height="${ih}" fill="transparent"/></svg>`;
  }
  const ST_COL = { "가동": "#2F6FD0", "대기": "#B0B8C1", "점검": "#E0A100", "정지": "#D33B3C" };
  function equipMap(e) {   // 설비맵 (예시): 구역을 흐름대로 놓고 설비를 상태 색으로
    return `<div class="eq-map">${e.zones.map((z, zi) => { const ms = e.rows.filter((r) => r.zone === z);
      return `<div class="eq-zone ${ms.length ? "" : "store"}"><div class="eq-zn">${esc(z)}</div>
        ${ms.map((m) => `<div class="eq-m" title="${esc(m.name)}, ${m.status}, ${m.util}%" style="border-color:${ST_COL[m.status]}"><i style="background:${ST_COL[m.status]}"></i>${esc(m.name)}</div>`).join("")}
      </div>${zi < e.zones.length - 1 ? '<div class="eq-arrow">→</div>' : ""}`; }).join("")}</div>
      <div class="lg">${Object.entries(ST_COL).map(([k, c]) => `<span><i class="bx" style="background:${c}"></i>${k}</span>`).join("")}</div>`;
  }
  const demoBand = (txt) => `<div class="q-band"><span class="q-sample">예시 데이터</span> ${txt}</div>`;

  async function renderFloor(D) {   // 주간 현장 (12/4): 수기 입력이라 주 단위, 매주 월요일 업데이트, 그 주 지금까지 기록 누적
    $app.innerHTML = shell(skeleton()); bindShell();
    if (!state.fweeks) state.fweeks = await (await api("/api/weeks")).json();
    const fw = state.fweeks, view = document.getElementById("view");
    if (!fw.available) { view.innerHTML = '<div class="empty" style="margin-top:30px">작업지시 표(전처리/plan_result_workorder.csv)가 없어 현장 화면 표시 불가</div>'; return; }
    if (!state.fweek || !fw.weeks.includes(state.fweek)) state.fweek = fw.last_week;
    const wkLabel = (s) => { const e = addD(s, 5); return `${s.slice(5).replace("-", ".")}~${e.slice(5).replace("-", ".")}`; };
    const sub = "주 단위, 매주 월요일에 지난주까지 반영";
    const pick = `<div class="fl-pick"><button class="btn-s sm" id="flp" aria-label="전 주">‹</button><select id="fls">${fw.weeks.map((w) =>
      `<option value="${w}" ${w === state.fweek ? "selected" : ""}>${wkLabel(w)} 주${w === fw.last_week ? " (최근)" : ""}</option>`).join("")}</select><button class="btn-s sm" id="fln" aria-label="다음 주">›</button></div>`;
    const head = D ? pageHead("현장 (주간)", sub, pick)
      : `<div class="hello rise hello-row"><span>현장 (주간)</span></div><p class="note" style="margin-top:4px">${sub}</p><div class="fl-bar">${pick}</div>`;
    view.innerHTML = head + skeleton();
    const bindHead = () => {
      const s = view.querySelector("#fls");
      s.onchange = () => { state.fweek = s.value; renderFloor(D); };
      const mv = (k) => { const i = fw.weeks.indexOf(state.fweek) + k; if (i >= 0 && i < fw.weeks.length) { state.fweek = fw.weeks[i]; renderFloor(D); } };
      view.querySelector("#flp").onclick = () => mv(-1); view.querySelector("#fln").onclick = () => mv(1);
    };
    bindHead();
    const d = await (await api(`/api/week_view?week=${state.fweek}`)).json(), e = d.equipment, sc = d.since;
    if (!state.fwG || (state.fwG !== "전체" && !d.workorders.some((r) => r.group === state.fwG))) state.fwG = "전체";
    if (!state.fwD) state.fwD = "전체";
    const fwCols = [{ k: "date", label: "계획 날짜", w: "92px" }, ...woCols];
    const gCols = [{ k: "name", label: "분류", html: (r) => `${dot(r.key)}<b>${esc(r.name)}</b>`, x: (r) => r.name },
      { k: "plan", label: "계획", num: true, html: (r) => fmt(r.plan) }, { k: "result", label: "실적", num: true, html: (r) => `<b>${fmt(r.result)}</b>` },
      { k: "rate", label: "달성률", num: true, html: (r) => rate(r.result, r.plan), x: (r) => (r.rate == null ? "" : `${r.rate.toFixed(0)}%`) },
      { k: "n_late", label: "생산 지연", num: true, hm: true }, { k: "n_none", label: "실적 없음", num: true, hm: true }];
    const state1 = d.complete ? `${esc(d.label)} 주 기록 완료` : `${esc(d.recorded_until || "-")}까지 누적 실적`;
    view.innerHTML = `${head}
      <div class="fl-note rise"><b>${state1}</b>, 다음 업데이트 ${esc(d.next_update)}, 현장 실적은 매주 월요일 수기 반영</div>
      <div class="grid-2">
        <section class="panel rise" style="--i:1"><div class="panel-h"><h2>${esc(d.label)} 주 생산 지표</h2><span>작업지시 ${d.n}건</span></div>
          <div class="fl-hero">${donut(d.rate, 150, 16, "주 달성률")}
            <div class="fl-kv"><div><span>계획</span><b class="num">${fmt(d.plan)}</b></div><div><span>실적</span><b class="num">${fmt(d.result)}</b></div>
              <div><span>잔여</span><b class="num">${fmt(Math.max(d.plan - d.result, 0))}</b></div><div><span>생산 지연, 실적 없음</span><b class="num">${d.n_late}, ${d.n_none}</b></div></div></div>
          <div class="fl-bar-wrap"><div class="fl-pbar"><i style="width:${Math.min(d.rate || 0, 100)}%;background:${rateCol(d.rate)}"></i></div><span class="muted">실적 ${fmt(d.result)} / 계획 ${fmt(d.plan)}</span></div>
          <div class="fl-since"><span>${esc(sc.from)}부터 ${esc(sc.to)}까지 누적 (${sc.n_weeks}주)</span>
            <b class="num">${sc.rate == null ? "-" : sc.rate.toFixed(1) + "%"}</b><span class="muted num">실적 ${fmt(sc.result)} / 계획 ${fmt(sc.plan)}</span></div></section>
        <section class="panel rise" style="--i:2"><div class="panel-h"><h2 data-tip="그 주 월요일부터 그날까지 실적을 더한 값\n누적 계획도 같은 방식">요일별 누적 실적</h2></div>
          <div class="lg"><span><i class="ln"></i>누적 실적</span><span><i class="ln dash" style="background:repeating-linear-gradient(90deg,#8B95A1 0 5px,transparent 5px 9px)"></i>누적 계획</span></div>
          <div class="chart" id="flw"></div><p class="chart-note">점에 마우스를 올리면 그날 계획/실적과 누적. 공장 휴무일은 선이 평평함 (예: 9/24~9/26 추석)</p></section>
      </div>
      <section class="panel rise" style="--i:3"><div class="panel-h"><h2>분류별 실적</h2><span>MES 실적 기준</span></div>${table("fg", gCols, d.groups, null, { click: false })}</section>
      <section class="panel rise" style="--i:5"><div class="panel-h"><h2>계획 수량 상위 5건</h2></div>
        <div class="fl-minis">${d.top5.map((r, i) => `<div class="fl-mini"><div class="fl-rank">${i + 1}</div>${donut(r.rate, 72, 9)}<div class="fl-mini-n" title="${esc(r.name)}">${esc(r.name)}</div>
          <div class="muted num">실적 ${fmt(r.result)} / 계획 ${fmt(r.plan)}</div><div class="muted num" style="font-size:11px">${esc(r.date)}, ${esc(r.workorder)}</div></div>`).join("") || '<div class="empty">해당 주 작업지시 없음</div>'}</div></section>
      <section class="panel rise" style="--i:6"><div class="panel-h"><h2>작업 상세 <small class="muted">${d.n}건 / 생산 지연 ${d.n_late} / 실적 없음 ${d.n_none}</small></h2><button class="btn-s sm" id="fwx">${ICON.download}내보내기</button></div>
        <p class="note" style="margin:0 4px 8px">LOT ID 자리 = 작업지시번호, 칸 제목을 누르면 정렬, 고른 분류/요일 그대로 내보내기</p>
        <div class="fw-filters">
          <div class="seg sm" id="fwg">${["전체", ...GROUP_ORDER_UI.filter((g) => d.workorders.some((r) => r.group === g))].map((g) =>
            `<button class="${state.fwG === g ? "on" : ""}" data-g="${esc(g)}">${g === "전체" ? "전체 분류" : dot(g) + esc(g)}</button>`).join("")}</div>
          <div class="seg sm" id="fwd">${["전체", ..."월화수목금토"].map((w) => `<button class="${state.fwD === w ? "on" : ""}" data-d="${w}">${w === "전체" ? "전체 요일" : w}</button>`).join("")}</div>
        </div><div class="fw-count" id="fwc"></div><div id="fwt"></div></section>
      <section class="panel rise" style="--i:7"><div class="panel-h"><h2>설비 현황 <small class="muted">예시</small></h2><span>${e.n}대 중 ${e.n_run}대 가동, 주 평균 가동률 ${e.avg_util}%</span></div>
        ${demoBand("MES에 설비 정보가 없어서 <b>화면 구성용 예시 값</b>. 실제 공장 설비 아님")}
        ${table("fe", [{ k: "code", label: "설비코드", w: "90px" }, { k: "name", label: "설비명" }, { k: "zone", label: "구역", hm: true },
          { k: "status", label: "상태", html: (r) => `<span class="st-b" style="background:${ST_COL[r.status]}22;color:${ST_COL[r.status] === "#B0B8C1" ? "#6B7684" : ST_COL[r.status]}">${r.status}</span>` },
          { k: "util", label: "주 평균 가동률", num: true, html: (r) => `<div class="share-cell"><span class="sbar"><i style="width:${r.util}%"></i></span>${r.util}%</div>` }], e.rows, null, { click: false })}
        <div class="panel-h sub"><h2>설비맵 <small class="muted">예시</small></h2><span>원재료 → 완제품 흐름</span></div>${equipMap(e)}</section>`;
    bindHead();
    const drawWo = () => {   // 작업 상세: 분류/요일로 고르기 (화면만 다시 그림, 서버 안 부름)
      const pick = d.workorders.filter((r) => (state.fwG === "전체" || r.group === state.fwG) && (state.fwD === "전체" || r.date.includes(`(${state.fwD})`)));
      const rows = sortRows("fw", fwCols, pick, { k: "plan", dir: "desc" });
      const late = pick.filter((r) => r.status === "late_1d" || r.status === "late_2d").length, none = pick.filter((r) => r.status === "no_result").length;
      view.querySelector("#fwc").textContent = `${rows.length}건 보임 / 계획 ${fmt(pick.reduce((a, r) => a + r.plan, 0))} / 실적 ${fmt(pick.reduce((a, r) => a + r.result, 0))} / 생산 지연 ${late} / 실적 없음 ${none}`;
      view.querySelector("#fwt").innerHTML = table("fw", fwCols, rows, { k: "plan", dir: "desc" }, { click: false, empty: "선택한 분류/요일에 작업지시 없음" });
      bindTable(view, "fw", { k: "plan", dir: "desc" }, drawWo);
      const pickExp = () => openExport({ title: "작업 상세", file: "workorders", cols: fwCols, rows,
        note: `${d.label} 주, 분류 ${state.fwG}, 요일 ${state.fwD}, 완제품, 작업지시 계획 날짜 기준` });
      view.querySelector("#fwx").onclick = pickExp;
    };
    view.querySelectorAll("#fwg button").forEach((b) => b.onclick = () => { state.fwG = b.dataset.g; view.querySelectorAll("#fwg button").forEach((x) => x.classList.toggle("on", x === b)); drawWo(); });
    view.querySelectorAll("#fwd button").forEach((b) => b.onclick = () => { state.fwD = b.dataset.d; view.querySelectorAll("#fwd button").forEach((x) => x.classList.toggle("on", x === b)); drawWo(); });
    drawWo();
    const draw = () => { const b = view.querySelector("#flw"); if (!b) return; b.innerHTML = weekSVG(d.days, Math.max(280, b.clientWidth));
      b.querySelectorAll(".fl-pt").forEach((c) => { const x = d.days[+c.dataset.i];
        c.onpointermove = (ev) => tip(ev, [[`${x.day} ${x.date}`, ""], [`실적 ${fmt(x.result)} / 계획 ${fmt(x.plan)}`, "그날", null],
          [fmt(x.cum_result), "누적 실적", VZ.act], [fmt(x.cum_plan), "누적 계획", VZ.sub], [`${x.n}건`, "그날 작업지시", null]]);
        c.onpointerleave = () => tip(null); }); };
    draw(); onResize(draw);
  }

  // =====================================================================
  // 내보내기 (모든 화면 공통): 지금 보는 표 / 기간별 데이터, 엑셀/CSV/PDF, 달력
  // =====================================================================
  const FMT = [["xlsx", "엑셀"], ["csv", "CSV"], ["pdf", "PDF"]];
  const iso = (d) => `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")}`;
  const parse = (s) => { const [y, m, d] = s.split("-").map(Number); return new Date(y, m - 1, d); };
  const addD = (s, n) => { const d = parse(s); d.setDate(d.getDate() + n); return iso(d); };
  const dayName = (s) => "일월화수목금토"[parse(s).getDay()];
  const nice = (s) => `${s.slice(5).replace("-", ".")}(${dayName(s)})`;
  function presets(b) {
    const m3 = parse(b.data_end); m3.setMonth(m3.getMonth() - 3); m3.setDate(m3.getDate() + 1);
    return [["다음 1주", b.fut_start, addD(b.fut_start, 5)], ["다음 2주", b.fut_start, addD(b.fut_start, 12)],
      ["다음 4주", b.fut_start, b.max], ["지난 3개월", iso(m3), b.data_end]];
  }
  async function download(res, fallback) {
    const name = (res.headers.get("Content-Disposition") || "").match(/filename="(.+)"/)?.[1] || fallback;
    const blob = await res.blob();
    if (window.pywebview?.api?.save_file) {   // 앱 창(desktop.py): '다른 이름으로 저장' 창으로 저장
      const b64 = await new Promise((ok, no) => {
        const r = new FileReader(); r.onload = () => ok(String(r.result).split(",")[1]); r.onerror = no;
        r.readAsDataURL(blob);
      });
      const saved = await window.pywebview.api.save_file(name, b64);
      return saved ? name : "";
    }
    const url = URL.createObjectURL(blob);
    const a = Object.assign(document.createElement("a"), { href: url, download: name });
    document.body.appendChild(a); a.click(); a.remove(); setTimeout(() => URL.revokeObjectURL(url), 2000);
    return name;
  }
  function calendar(x, b) {   // 한 달 달력: 처음 누르면 시작, 다음에 누르면 끝
    const base = x.cal || parse(x.start || b.fut_start);
    const y = base.getFullYear(), m = base.getMonth(), first = new Date(y, m, 1), days = new Date(y, m + 1, 0).getDate();
    const minM = parse(b.min), maxM = parse(b.max);
    const canPrev = new Date(y, m, 0) >= new Date(minM.getFullYear(), minM.getMonth(), 1);
    const canNext = new Date(y, m + 1, 1) <= maxM;
    let cells = "";
    for (let i = 0; i < first.getDay(); i++) cells += "<i></i>";
    for (let d = 1; d <= days; d++) {
      const s = iso(new Date(y, m, d)), off = s < b.min || s > b.max, sun = new Date(y, m, d).getDay() === 0;
      const inR = x.start && x.end && s >= x.start && s <= x.end, edge = s === x.start || s === x.end;
      const kind = s <= b.data_end ? "past" : s >= b.fut_start ? "fut" : "";
      cells += `<button class="cd ${kind} ${inR ? "in" : ""} ${edge ? "edge" : ""} ${sun ? "sun" : ""}" data-d="${s}" ${off ? "disabled" : ""}>${d}</button>`;
    }
    return `<div class="cal"><div class="cal-h"><button class="cal-nav" data-m="-1" ${canPrev ? "" : "disabled"} aria-label="이전 달">‹</button>
      <b>${y}년 ${m + 1}월</b><button class="cal-nav" data-m="1" ${canNext ? "" : "disabled"} aria-label="다음 달">›</button></div>
      <div class="cal-w">${"일월화수목금토".split("").map((w) => `<span>${w}</span>`).join("")}</div><div class="cal-g">${cells}</div>
      <div class="lg cal-lg"><span><i class="bx" style="background:#EEF0F3"></i>실적 있는 기간</span><span><i class="bx" style="background:#E7EFFB"></i>예측 기간</span></div></div>`;
  }
  async function openExport(view) {
    if (!state.bounds) state.bounds = await (await api("/api/bounds")).json();
    const b = state.bounds, x = state.xp;
    if (!x.start) { x.start = b.fut_start; x.end = b.max; }
    x.mode = view ? "view" : "range";
    const sh = openSheet(`<h3>내보내기</h3><div class="s-sub">파일 형식과 기간 선택</div><div id="xpb"></div>`, false);
    sh.classList.add("xp-sheet");
    const body = sh.querySelector("#xpb");
    const opt = (n, v, l, cur) => `<button class="pill ${cur === v ? "on" : ""}" data-n="${n}" data-v="${v}">${l}</button>`;
    const draw = () => {
      const days = x.start && x.end ? Math.round((parse(x.end) - parse(x.start)) / 864e5) + 1 : 0;
      body.innerHTML = `
        <div class="opt-label">내용</div>
        <div class="opts">${view ? opt("mode", "view", `지금 보는 표, ${esc(view.title)} (${view.rows.length}줄)`, x.mode) : ""}${opt("mode", "range", "기간별 생산 데이터", x.mode)}</div>
        <div class="opt-label">파일 형식</div>
        <div class="opts">${FMT.map(([v, l]) => opt("fmt", v, l, x.fmt)).join("")}</div>
        ${x.mode === "range" ? `
          <div class="opt-2"><div><div class="opt-label">범위</div>
          <div class="opts">${[["all", "분류 + 품목"], ["group", "분류만"], ["item", "품목만"]].map(([v, l]) => opt("level", v, l, x.level)).join("")}</div></div>
          <div><div class="opt-label">단위</div><div class="opts">${[["day", "일"], ["week", "주"], ["month", "월"]].map(([v, l]) => opt("grain", v, l, x.grain)).join("")}</div></div></div>
          <div class="opt-label">기간</div>
          <div class="opts">${presets(b).map(([l, s, e]) => `<button class="pill ${x.start === s && x.end === e ? "on" : ""}" data-ps="${s}" data-pe="${e}">${l}</button>`).join("")}</div>
          <div class="range-txt">${x.start ? nice(x.start) : "시작 날짜"} ~ ${x.end ? nice(x.end) : "<span class='muted'>끝 날짜 선택</span>"}
            ${days ? `<span class="muted">, ${days}일</span>` : ""}</div>
          ${calendar(x, b)}
          <p class="muted xp-note">지난 기간은 계획/실적, ${nice(b.fut_start)}부터는 예측과 범위 포함. 고를 수 있는 날짜: ${nice(b.min)} ~ ${nice(b.max)}</p>`
        : `<p class="muted xp-note">검색/필터/정렬한 그대로 저장. 엑셀/PDF에는 칸별 설명 포함.</p>`}
        <button class="btn" id="go" ${x.mode === "range" && !(x.start && x.end) ? "disabled" : ""}>${ICON.download}${FMT.find(([v]) => v === x.fmt)[1]} 파일로 받기</button>`;
      body.querySelectorAll("[data-n]").forEach((el) => el.onclick = () => { x[el.dataset.n] = el.dataset.v; draw(); });
      body.querySelectorAll("[data-ps]").forEach((el) => el.onclick = () => { x.start = el.dataset.ps; x.end = el.dataset.pe; x.cal = parse(x.start); draw(); });
      body.querySelectorAll(".cal-nav").forEach((el) => el.onclick = () => { const c = x.cal || parse(x.start || b.fut_start); x.cal = new Date(c.getFullYear(), c.getMonth() + Number(el.dataset.m), 1); draw(); });
      body.querySelectorAll(".cd[data-d]").forEach((el) => el.onclick = () => {
        const d = el.dataset.d; x.cal = parse(d);
        if (!x.start || x.end) { x.start = d; x.end = ""; } else if (d < x.start) { x.end = x.start; x.start = d; } else x.end = d;
        draw();
      });
      body.querySelector("#go").onclick = async (ev) => {
        const btn = ev.currentTarget; btn.disabled = true;
        try {
          let res, n;
          if (x.mode === "view" && view) {
            const columns = [], getters = [];
            view.cols.forEach((c) => (c.xs || [[c.label, c.x || ((r) => r[c.k])]]).forEach(([label, fn]) => { columns.push(label); getters.push(fn); }));
            res = await api("/api/export_view", { method: "POST", body: JSON.stringify({ title: view.title, file: view.file, fmt: x.fmt, columns,
              rows: view.rows.map((r) => getters.map((gt) => { const v = gt(r); return v == null ? "" : v; })), note: view.note || "" }) });
            n = `${view.rows.length}줄`;
          } else {
            res = await api(`/api/export?fmt=${x.fmt}&level=${x.level}&grain=${x.grain}&start=${x.start}&end=${x.end}`);
            n = `${nice(x.start)} ~ ${nice(x.end)}`;
          }
          if (!(await download(res, `plancast.${x.fmt}`))) { btn.disabled = false; return; }   // 앱 창에서 저장 취소
          closeSheet(); toast(`${FMT.find(([v]) => v === x.fmt)[1]} 파일을 내보냈습니다. (${n})`);
        } catch (err) { if (err.message !== "login") toast(err.message); btn.disabled = false; }
      };
    };
    draw();
  }
  document.addEventListener("click", (e) => { if (e.target.closest(".hello-row #xl")) openExport(null); });

  // ---------- 시스템 구성 (12/17 3차 멘토링: 실제 공장에 들어간다고 보고, 무엇을 받아 무엇을 내주는지) ----------
  function renderArch() {
    $app.innerHTML = shell(""); bindShell();
    const box = (t, lines, cls = "") => `<div class="ar-box ${cls}"><div class="ar-t">${t}</div>${lines.map((l) => `<div class="ar-l">${l}</div>`).join("")}</div>`;
    const row = (a, b, c, d) => `<tr><td>${a}</td><td>${b}</td><td>${c}</td><td>${d}</td></tr>`;
    const guard = (t) => `<span class="ar-g">가드레일: ${t}</span>`;   // 12/31: 4차 멘토링 가드레일이 어느 단계에 있는지
    document.getElementById("view").innerHTML = `
      ${pageHead("시스템 구성", "공장 PC 한 대에서 동작, 회사 데이터는 공장 밖으로 나가지 않음")}
      <section class="panel"><div class="panel-h"><h2>전체 구조</h2></div>
        <div class="ar">
          <div class="ar-col"><div class="ar-h">입력 데이터</div>
            ${box("MES", ["생산계획, 생산결과", "원료 투입, 품목정보", "엑셀 파일 (매주)"])}
            ${box("외부 데이터", ["검색량 (네이버 데이터랩)", "공휴일 표"])}
          </div>
          <div class="ar-arrow">→</div>
          <div class="ar-col ar-core"><div class="ar-h">PlanCast 서버 (공장 PC)</div>
            ${box("1. 데이터 정리", ["파일 종류 자동 확인", "주 단위 표로 정리", guard("이상값 알림")])}
            ${box("2. 생산량 예측", ["분류 6개, 품목 55개", "1~4주 앞"])}
            ${box("3. 챗봇 싸리", ["앱 데이터로만 답변", "외부 AI 미사용", guard("애매한 질문 되묻기")])}
            <div class="ar-store">저장: 공장 PC 안 파일 (원본, 정리본, 예측 결과)</div>
          </div>
          <div class="ar-arrow">→</div>
          <div class="ar-col"><div class="ar-h">출력 결과</div>
            ${box("화면", ["생산 현황, 계획 점검", "생산 계획, 현장", guard("계획 입력 실수 알림")])}
            ${box("파일", ["엑셀, CSV, PDF 내보내기", "대표 보고용 표와 그래프"])}
            ${box("다른 시스템으로", ["MES, ERP에 주간 예측값 전달", "JSON 데이터 (연결 예정)"], "plan")}
          </div>
        </div>
        <div class="lg ar-lg"><span><i class="bx"></i>사용 중</span><span><i class="bx plan"></i>연결 예정 (장비 구입 또는 회사 시스템 연결 뒤)</span><span><i class="bx guard"></i>가드레일 (잘못된 입력과 질문을 걸러 내는 안전장치)</span></div>
      </section>
      <section class="panel ar-guard"><div class="panel-h"><h2>가드레일</h2></div>
        <div class="dt-wrap"><table class="dt"><thead><tr><th>위치</th><th>이름</th><th>확인하는 상황</th><th>앱의 동작</th></tr></thead><tbody>
          ${row("데이터 넣기", "이상값 알림", "하루 수량이 이전 하루 최대의 3배 초과 또는 0보다 작음", "반영 전에 표로 알림")}
          ${row("생산 계획", "계획 입력 실수 알림", "품목 계획이 지금까지 주간 최대의 2배 초과", "저장 전에 확인 질문")}
          ${row("챗봇", "애매한 질문 되묻기", "품목 이름이나 기간이 분명하지 않음", "버튼으로 다시 질문")}
          ${row("챗봇", "범위 밖 질문 안내", "날씨, 주식처럼 앱 데이터로 답할 수 없는 질문", "답할 수 없다고 안내")}
        </tbody></table></div></section>
      <div class="grid-2">
        <section class="panel"><div class="panel-h"><h2>주고받는 데이터</h2></div>
          <div class="dt-wrap"><table class="dt"><thead><tr><th>방향</th><th>연계 대상</th><th>내용</th><th>주기</th></tr></thead><tbody>
            ${row("받기", "MES", "생산계획, 생산결과, 원료, 품목정보", "매주 월요일")}
            ${row("받기", "네이버 데이터랩", "제품 관련 검색어 5개 일별 검색량", "매주")}
            ${row("주기", "생산 관리자", "이번 주 예측값, 계획 점검 결과", "매주")}
            ${row("주기", "MES, ERP", "분류별, 품목별 주간 예측값과 예측 범위", "매주 (연결 예정)")}
          </tbody></table></div></section>
        <section class="panel"><div class="panel-h"><h2>제공 중인 API 목록 (JSON)</h2></div>
          <div class="dt-wrap"><table class="dt"><thead><tr><th>주소</th><th>내용</th></tr></thead><tbody>
            <tr><td><code>/api/forecast</code></td><td>분류별, 품목별 1~4주 예측값과 예측 범위</td></tr>
            <tr><td><code>/api/plan</code></td><td>계획과 실적 비교</td></tr>
            <tr><td><code>/api/week_view</code></td><td>주간 현장 실적</td></tr>
            <tr><td><code>/api/export</code></td><td>엑셀, CSV, PDF 파일</td></tr>
            <tr><td><code>/api/data/apply</code></td><td>새 MES 파일 반영</td></tr>
          </tbody></table></div>
          <p class="arch-p">지금은 로그인한 화면에서만 사용. 다른 시스템과 연결하려면 접근 키와 HTTPS 설정 필요</p></section>
      </div>`;
  }

  // ---------- 시작 ----------
  async function render() {
    closeSheet(); window.onresize = null; if (typeof tip === "function") tip(null);
    if (!state.user) return renderLogin();
    window.scrollTo({ top: 0 });
    const r = route();
    try {
      const D = isDesk();
      if (r === "items") await (D ? renderItemsDesk() : renderItems());
      else if (r === "make") await renderMake();
      else if (r === "plan") await (D ? renderPlanDesk() : renderPlan());
      else if (r === "floor") await renderFloor(D);
      else if (r === "data") await renderData();
      else if (r === "arch") renderArch();
      else await (D ? renderHomeDesk() : renderHome());
    } catch (err) { if (err.message !== "login") toast(err.message); }
  }
  window.addEventListener("hashchange", render);
  try { if (localStorage.getItem("pc_big")) document.body.classList.add("big"); } catch { /* 무시 */ }
  document.body.classList.add("ui-desk");
  (async () => {
    try { const me = await (await fetch("/api/me", { credentials: "same-origin" })).json(); state.user = me.user; state.savedId = me.saved_id || ""; state.credits = me.credits || []; state.base = me.base_week || ""; state.period = me.period || ""; state.range = me.range || null; }
    catch { /* 서버 연결 실패 */ }
    render();
  })();
})();
