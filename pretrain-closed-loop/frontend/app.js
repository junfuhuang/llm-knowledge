/* Full-Lifecycle LLM Closed-Loop Workbench Frontend (Pre-training + Post-training + Eval/Inference) */
(function () {
  "use strict";

  const state = {
    activeTab: "dashboard",
    globalTrack: "", // "" | "pretrain" | "posttrain" | "eval_infer"
    calcMode: "post", // "post" | "pre"
    dashboard: null,
    roadmap: [],
    roadmapStage: "",
    roadmapPillar: "",
    reports: [],
    reportViewMode: "cards",
    selectedMatrixIds: new Set(),
    signals: [],
    signalStatus: "",
    experiments: [],
    evaluations: [],
    evalStageFilter: "",
    lastPreCalc: null,
    lastPostCalc: null,
  };

  const TRACK_META = {
    pretrain: { label: "① 预训练 & Mid-train [主干]", cls: "tag-blue" },
    posttrain: { label: "② 后训练 & RL [主干]", cls: "tag-green" },
    eval_infer: { label: "③ 评测 · 推理 · 沙箱 [主干]", cls: "tag-amber" },
    frontier_ext: { label: "④ 高阶选修 (多模态/算子/记忆/压缩)", cls: "tag-purple" },
  };

  const TAB_META = {
    dashboard: {
      title: "大模型全栈技术闭环总览",
      sub: "预训练底座 · 后训练强化学习 (SFT/DPO/GRPO) · 科学评测防污染 · 高效推理与沙箱全链路",
    },
    roadmap: {
      title: "分赛道系统打底路线图",
      sub: "CS336 & Smol/Ultra-Scale Playbooks (预训练) + RLHF Book & TÜLU 3/DAPO/verl (后训练) + vLLM & 去污染评测",
    },
    reports: {
      title: "全栈技术报告 6 维精读与对比矩阵",
      sub: "按统一 6 个核心维度横向拆解预训练基座、GRPO/DAPO 后训练配方与推理评测体系",
    },
    signals: {
      title: "高信噪比全栈追踪管道 (Signal Inbox)",
      sub: "捕获预训练、RLVR/在线蒸馏与训推系统信号，一键晋升 6 维精读或转化为 H20/P800 单卡实验",
    },
    lab: {
      title: "单卡 (H20 / P800) 实验账本 & 训推双模推演器",
      sub: "支持后训练 GRPO 采样耗时/KV显存推演 + 预训练 6ND 算力推演 + 踩坑复盘记录",
    },
    evals: {
      title: "模型训后多维测评成绩单 & 跨阶段演进榜",
      sub: "BPB 跨词表评估 · 选项对数似然 · 无偏 Pass@1 vs Pass@8 推理上限 · 13-gram 去污染体检 · 错题飞轮回流",
    },
  };

  function esc(str) {
    if (str === null || str === undefined) return "";
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function trackBadge(trk) {
    const m = TRACK_META[trk] || TRACK_META.pretrain;
    return '<span class="tag ' + m.cls + '">' + esc(m.label) + "</span>";
  }

  async function api(path, options) {
    const opts = Object.assign({ headers: { "Content-Type": "application/json" } }, options || {});
    const res = await fetch(path, opts);
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || ("HTTP " + res.status));
    return data;
  }

  function toast(msg) {
    const box = document.getElementById("toastContainer");
    const el = document.createElement("div");
    el.className = "toast";
    el.textContent = msg;
    box.appendChild(el);
    setTimeout(function () { el.remove(); }, 3600);
  }

  function setGlobalTrack(trk) {
    state.globalTrack = trk;
    document.querySelectorAll("#globalTrackBar .chip").forEach(function (c) {
      c.classList.toggle("active", c.dataset.track === trk);
    });
    if (trk === "posttrain" || trk === "eval_infer") {
      setCalcMode("post");
    } else if (trk === "pretrain") {
      setCalcMode("pre");
    }
    reloadActiveTab();
  }

  function switchTab(tab) {
    state.activeTab = tab;
    document.querySelectorAll(".nav-btn").forEach(function (btn) {
      btn.classList.toggle("active", btn.dataset.tab === tab);
    });
    document.querySelectorAll(".tab-panel").forEach(function (panel) {
      panel.classList.toggle("active", panel.id === "panel-" + tab);
    });
    const meta = TAB_META[tab] || TAB_META.dashboard;
    document.getElementById("pageTitle").textContent = meta.title;
    document.getElementById("pageSubtitle").textContent = meta.sub;
    reloadActiveTab();
  }

  function reloadActiveTab() {
    const tab = state.activeTab;
    if (tab === "dashboard") refreshDashboard();
    if (tab === "roadmap") loadRoadmap();
    if (tab === "reports") loadReports();
    if (tab === "signals") loadSignals();
    if (tab === "lab") {
      if (state.calcMode === "post") runPostCalculator();
      else runPreCalculator();
      loadExperiments();
    }
    if (tab === "evals") loadEvaluations();
  }

  /* ---------------- Dashboard ---------------- */
  async function refreshDashboard() {
    const qs = state.globalTrack ? ("?track=" + encodeURIComponent(state.globalTrack)) : "";
    const d = await api("/api/dashboard" + qs);
    state.dashboard = d;

    document.getElementById("badgeRoadmap").textContent = d.roadmap.progress_pct + "%";
    document.getElementById("badgeReports").textContent = d.reports.total;
    document.getElementById("badgeSignals").textContent = d.signals.inbox;
    document.getElementById("badgeLab").textContent = d.experiments.total;
    if (d.evaluations) {
      document.getElementById("badgeEvals").textContent = d.evaluations.total;
    }

    const trkEl = document.getElementById("tracksOverviewGrid");
    const focusDeskEl = document.getElementById("focusedTrackDesk");
    const titleEl = document.getElementById("panoramaTitle");
    const tagEl = document.getElementById("panoramaTag");

    if (!state.globalTrack) {
      // Panorama Mode: Show all 4 tracks
      trkEl.classList.remove("hidden");
      focusDeskEl.classList.add("hidden");
      titleEl.textContent = "大模型 100% 零盲区全景地图（点击下方任一赛道卡片，立即进入该赛道专属死磕作战台）";
      tagEl.textContent = "全景四大赛道总览";
      tagEl.className = "tag tag-green";

      const trackDescs = {
        pretrain: "【核心主干 · 必死磕】分词器 · 现代注意力/MoE · 万亿数据清洗 · Muon/FP8 · 5D并行 · Mid-training 退火",
        posttrain: "【核心主干 · 必死磕】精调 SFT 冷启动 · On-Policy DPO · GRPO/DAPO 可验证强化学习 · Agentic RL & 在线蒸馏",
        eval_infer: "【核心主干 · 必死磕】防泄漏去污染评测 (Pass@k/SWE-bench) · vLLM/SGLang Prefix Cache & 量化 · 判题沙箱与安全",
        frontier_ext: "【全景选修 · 主干后按需深挖】横向：原生多模态音视频/GUI ｜ 向下：GPU/XPU 架构与 Triton 融合算子 ｜ 向上：记忆压缩与 Agentic RAG ｜ 落地：剪枝蒸馏与模型融合",
      };
      trkEl.innerHTML = ["pretrain", "posttrain", "eval_infer", "frontier_ext"].map(function (k) {
        const t = (d.tracks && d.tracks[k]) || { label: k, roadmap_done: 0, roadmap_total: 0, progress_pct: 0, reports_count: 0, experiments_count: 0 };
        return (
          '<div class="flow-step js-trk-card" data-track="' + k + '">' +
          "<div style='display:flex;justify-content:space-between;align-items:center'>" +
            trackBadge(k) +
            "<span class='muted-text'>" + t.roadmap_done + "/" + t.roadmap_total + " 通关 · 点击进入专注台 →</span>" +
          "</div>" +
          '<div class="flow-step-metric" style="margin-top:8px">' + t.reports_count + " 篇精读 · " + t.experiments_count + " 组实验</div>" +
          '<div class="flow-step-desc">' + esc(trackDescs[k]) + "</div>" +
          "</div>"
        );
      }).join("");

      trkEl.querySelectorAll(".js-trk-card").forEach(function (card) {
        card.addEventListener("click", function () {
          setGlobalTrack(card.dataset.track);
        });
      });
    } else {
      // Focused Single-Track Command Mode: Hide other 3 tracks and show immediate next actions!
      trkEl.classList.add("hidden");
      focusDeskEl.classList.remove("hidden");
      const tm = TRACK_META[state.globalTrack] || TRACK_META.pretrain;
      titleEl.textContent = "当前专注作战台：" + tm.label + "（已自动屏蔽其他支线干扰）";
      tagEl.textContent = "专注死磕模式";
      tagEl.className = "tag tag-blue";

      const actionsHtml = (d.next_actions || []).map(function (a) {
        const stTag = a.status === "in_progress"
          ? '<span class="tag tag-blue">当前主攻</span>'
          : '<span class="tag tag-amber">下一步待啃</span>';
        const extBtn = a.resource_url
          ? '<a class="btn btn-sm btn-ghost" href="' + esc(a.resource_url) + '" target="_blank">原版公开教材 ↗</a>'
          : "";
        return (
          '<div style="padding:12px 14px;background:var(--bg-input);border:1px solid var(--border);border-radius:8px;margin-bottom:10px">' +
            '<div style="display:flex;justify-content:space-between;gap:8px;align-items:center;flex-wrap:wrap;margin-bottom:6px">' +
              '<div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap">' +
                stTag +
                '<span class="tag tag-purple">' + esc(a.pillar) + "</span>" +
                '<span class="muted-text">Stage ' + a.stage + " · " + esc(a.resource_name) + "</span>" +
              "</div>" +
              '<div style="display:flex;gap:6px">' +
                '<button class="btn btn-sm btn-primary js-open-reader" data-id="' + a.id + '">开始学习：阅读精讲 & 源码 →</button>' +
                extBtn +
              "</div>" +
            "</div>" +
            '<div style="font-weight:600;color:#fff;margin-bottom:4px">' + esc(a.title) + "</div>" +
            '<div class="muted-text">产出标准：' + esc(a.deliverable) + "</div>" +
          "</div>"
        );
      }).join("") || '<div class="muted-text">本赛道全部节点已通关！</div>';

      const expsHtml = (d.next_experiments || []).map(function (e) {
        return (
          '<div style="padding:12px 14px;background:var(--bg-input);border:1px solid var(--border);border-radius:8px;margin-bottom:10px">' +
            '<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px">' +
              '<div><span class="tag tag-purple">' + esc(e.exp_code) + '</span> <span class="muted-text">' + esc(e.hardware_spec) + " · ~" + (e.est_vram_gb || "-") + " GB</span></div>" +
              '<button class="btn btn-sm btn-success js-open-starter-doc">查看实操命令 & 脚本 →</button>' +
            "</div>" +
            '<div style="font-weight:600;color:#fff">' + esc(e.title) + "</div>" +
          "</div>"
        );
      }).join("");

      focusDeskEl.innerHTML =
        '<div style="display:flex;gap:10px;flex-wrap:wrap;margin-bottom:14px">' +
          '<button class="btn btn-primary js-focus-goto" data-tab="roadmap">进入 01 · 本赛道完整打底清单 (' + d.roadmap.total + ' 项) →</button>' +
          '<button class="btn btn-success js-focus-goto" data-tab="reports">进入 02 · 本赛道 6 维精读报告 (' + d.reports.total + ' 篇) →</button>' +
          '<button class="btn btn-amber js-focus-goto" data-tab="lab">进入 04 · 本赛道单卡实验 & 推演 (' + d.experiments.total + ' 组) →</button>' +
          '<button class="btn btn-ghost" id="btnBackToAllTracks">← 返回四赛道全景总图</button>' +
        "</div>" +
        '<div class="grid-2col">' +
          '<div><h4 style="margin-bottom:8px;color:#9ec2ff">本赛道当前优先死磕任务（Top 4）</h4>' + actionsHtml + "</div>" +
          '<div><h4 style="margin-bottom:8px;color:#9ef0d8">本赛道配套单卡实战实验</h4>' + expsHtml + "</div>" +
        "</div>";

      focusDeskEl.querySelectorAll(".js-focus-goto").forEach(function (b) {
        b.addEventListener("click", function () { switchTab(b.dataset.tab); });
      });
      focusDeskEl.querySelectorAll(".js-open-reader").forEach(function (b) {
        b.addEventListener("click", function () { openStudyReader(Number(b.dataset.id)); });
      });
      focusDeskEl.querySelectorAll(".js-open-starter-doc").forEach(function (b) {
        b.addEventListener("click", function () {
          const firstId = (d.next_actions && d.next_actions[0]) ? d.next_actions[0].id : 1;
          openStudyReader(firstId, "starter-README.md");
        });
      });
      document.getElementById("btnBackToAllTracks").addEventListener("click", function () {
        setGlobalTrack("");
      });
    }

    const flowSteps = [
      {
        step: "Step 1 · 全栈捕获",
        title: "高信噪比追踪池",
        metric: d.signals.inbox + " 待分拣 / " + d.signals.total + " 总计",
        desc: "预训练 · RLVR · 推理系统论文与系统卡",
        tab: "signals",
      },
      {
        step: "Step 2 · 分赛道打底",
        title: "三大赛道课程体系",
        metric: d.roadmap.done + " / " + d.roadmap.total + " (" + d.roadmap.progress_pct + "%)",
        desc: "CS336 · RLHF Book · TÜLU 3 · vLLM",
        tab: "roadmap",
      },
      {
        step: "Step 3 · 统一拆解",
        title: "6 维技术报告矩阵",
        metric: d.reports.completed + " 篇完结 / " + d.reports.drafts + " 在读",
        desc: "DeepSeek-V4/R1 · OLMo 3 · DAPO · Qwen3",
        tab: "reports",
      },
      {
        step: "Step 4 · 单卡实战",
        title: "H20/P800 实验账本",
        metric: d.experiments.total + " 组实验方案",
        desc: "30M-85M 预训练消融 + 1.5B-8B GRPO",
        tab: "lab",
      },
      {
        step: "Step 5 · 训后打分",
        title: "测评成绩单 & 错题飞轮",
        metric: (d.evaluations ? d.evaluations.total : 0) + " 份成绩单",
        desc: "BPB · 选项似然 · Pass@k · 去污染核查",
        tab: "evals",
      },
    ];

    const flowEl = document.getElementById("loopFlowGrid");
    flowEl.innerHTML = flowSteps.map(function (s, idx) {
      return (
        '<div class="flow-step" data-idx="' + idx + '">' +
        '<div class="flow-step-num">' + esc(s.step) + "</div>" +
        '<div class="flow-step-title">' + esc(s.title) + "</div>" +
        '<div class="flow-step-metric">' + esc(s.metric) + "</div>" +
        '<div class="flow-step-desc">' + esc(s.desc) + "</div>" +
        "</div>"
      );
    }).join("");

    flowEl.querySelectorAll(".flow-step").forEach(function (card) {
      card.addEventListener("click", function () {
        const item = flowSteps[Number(card.dataset.idx)];
        if (item.action === "export") exportVault();
        else if (item.tab) switchTab(item.tab);
      });
    });

    document.getElementById("stageProgressList").innerHTML = [1, 2, 3, 4].map(function (num) {
      const st = d.roadmap.stages[String(num)];
      if (!st) return "";
      return (
        "<div>" +
        '<div class="progress-row-head">' +
        "<span><strong>" + esc(st.stage_name) + "</strong></span>" +
        '<span class="muted-text">' + st.done + " / " + st.total + " (" + st.progress_pct + "%)</span>" +
        "</div>" +
        '<div class="progress-track"><div class="progress-fill" style="width:' + st.progress_pct + '%"></div></div>' +
        "</div>"
      );
    }).join("");

    document.getElementById("pillarStatsList").innerHTML = d.roadmap.pillars.map(function (p) {
      const pct = Math.min(100, Math.round((p.avg_mastery / 5.0) * 100));
      return (
        "<div>" +
        '<div class="progress-row-head">' +
        "<span><strong>" + esc(p.pillar) + "</strong> <span class='muted-text'>(完成 " + p.done + "/" + p.total + ")</span></span>" +
        '<span class="tag tag-purple">掌握度 ' + p.avg_mastery + " / 5</span>" +
        "</div>" +
        '<div class="progress-track"><div class="progress-fill" style="width:' + pct + '%"></div></div>' +
        "</div>"
      );
    }).join("");

    document.getElementById("recentEventsList").innerHTML = d.recent_events.map(function (ev) {
      return (
        '<div class="event-item">' +
        '<span class="tag tag-blue">' + esc(ev.event_type) + "</span>" +
        '<span style="flex:1">' + esc(ev.summary) + "</span>" +
        '<span class="event-time">' + esc(ev.created_at) + "</span>" +
        "</div>"
      );
    }).join("");
  }

  /* ---------------- 1. Multi-Track Roadmap ---------------- */
  async function loadRoadmap() {
    const params = [];
    if (state.globalTrack) params.push("track=" + encodeURIComponent(state.globalTrack));
    if (state.roadmapStage) params.push("stage=" + encodeURIComponent(state.roadmapStage));
    if (state.roadmapPillar) params.push("pillar=" + encodeURIComponent(state.roadmapPillar));
    const qs = params.length ? "?" + params.join("&") : "";
    const res = await api("/api/roadmap" + qs);
    state.roadmap = res.items;
    renderRoadmap();
  }

  function renderRoadmap() {
    const container = document.getElementById("roadmapContainer");
    if (!state.roadmap.length) {
      container.innerHTML = '<div class="card muted-text">当前筛选条件下暂无学习节点。</div>';
      return;
    }

    const groups = [];
    const groupMap = {};
    state.roadmap.forEach(function (item) {
      const key = item.track + "::" + item.stage + "::" + item.stage_name;
      if (!groupMap[key]) {
        groupMap[key] = { name: item.stage_name, track: item.track, items: [] };
        groups.push(groupMap[key]);
      }
      groupMap[key].items.push(item);
    });

    const statusLabel = {
      todo: { text: "待开始", cls: "tag-amber" },
      in_progress: { text: "学习中", cls: "tag-blue" },
      done: { text: "已通关", cls: "tag-green" },
    };

    container.innerHTML = groups.map(function (grp) {
      const cards = grp.items.map(function (item) {
        const st = statusLabel[item.status] || statusLabel.todo;
        const stars = "★".repeat(item.mastery_level) + "☆".repeat(5 - item.mastery_level);
        const resLink = item.resource_url
          ? '<a href="' + esc(item.resource_url) + '" target="_blank" style="color:#7eb0ff">' + esc(item.resource_name) + " ↗</a>"
          : esc(item.resource_name);

        return (
          '<div class="roadmap-item-card ' + (item.status === "done" ? "done" : "") + '">' +
          '<div class="roadmap-main">' +
          '<div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap">' +
            trackBadge(item.track) +
            '<span class="tag tag-purple">' + esc(item.pillar) + "</span>" +
            '<span class="tag ' + st.cls + '">' + st.text + "</span>" +
            '<span class="muted-text">' + stars + " (" + item.mastery_level + "/5)</span>" +
          "</div>" +
          '<div class="roadmap-title">' + esc(item.title) + "</div>" +
          '<div class="roadmap-meta"><strong>核心教材/源码：</strong>' + resLink + "</div>" +
          '<div class="roadmap-meta"><strong>闭环产出标准：</strong>' + esc(item.deliverable) + "</div>" +
          (item.study_notes ? '<div class="roadmap-notes"><strong>学习笔记：</strong>' + esc(item.study_notes) + "</div>" : "") +
          "</div>" +
          '<div class="roadmap-controls">' +
          '<button class="btn btn-sm btn-primary btn-block js-open-reader" data-id="' + item.id + '">阅读精讲 & 源码 →</button>' +
          '<select class="input-select btn-sm js-rm-status" data-id="' + item.id + '" style="width:100%">' +
            '<option value="todo"' + (item.status === "todo" ? " selected" : "") + ">状态：待开始</option>" +
            '<option value="in_progress"' + (item.status === "in_progress" ? " selected" : "") + ">状态：学习中</option>" +
            '<option value="done"' + (item.status === "done" ? " selected" : "") + ">状态：已通关</option>" +
          "</select>" +
          '<div style="display:flex;gap:6px">' +
            '<button class="btn btn-sm js-rm-edit" data-id="' + item.id + '">笔记/编辑</button>' +
            '<button class="btn btn-sm btn-danger js-rm-del" data-id="' + item.id + '">删除</button>' +
          "</div>" +
          "</div>" +
          "</div>"
        );
      }).join("");

      return (
        '<div class="roadmap-stage-block">' +
        '<div class="roadmap-stage-header">' + esc(grp.name) + "</div>" +
        cards +
        "</div>"
      );
    }).join("");

    container.querySelectorAll(".js-open-reader").forEach(function (btn) {
      btn.addEventListener("click", function () {
        openStudyReader(Number(btn.dataset.id));
      });
    });

    container.querySelectorAll(".js-rm-status").forEach(function (sel) {
      sel.addEventListener("change", async function () {
        await api("/api/roadmap/" + Number(sel.dataset.id), {
          method: "PUT",
          body: JSON.stringify({ status: sel.value }),
        });
        toast("学习节点状态已更新");
        await loadRoadmap();
        refreshDashboard();
      });
    });

    container.querySelectorAll(".js-rm-edit").forEach(function (btn) {
      btn.addEventListener("click", function () {
        const item = state.roadmap.find(function (r) { return r.id === Number(btn.dataset.id); });
        if (item) openRoadmapModal(item);
      });
    });

    container.querySelectorAll(".js-rm-del").forEach(function (btn) {
      btn.addEventListener("click", async function () {
        if (!confirm("确认删除该学习节点？")) return;
        await api("/api/roadmap/" + Number(btn.dataset.id), { method: "DELETE" });
        toast("已删除学习节点");
        loadRoadmap();
        refreshDashboard();
      });
    });
  }

  function openRoadmapModal(item) {
    const isEdit = Boolean(item && item.id);
    const d = item || {
      track: state.globalTrack || "posttrain",
      stage: 1,
      pillar: "RLVR & Agentic",
      title: "",
      resource_name: "",
      resource_url: "",
      deliverable: "",
      status: "todo",
      mastery_level: 0,
      study_notes: "",
    };

    const pillars = [
      "Architecture", "Data", "Optimization", "Infra", "Mid-training",
      "Alignment & SFT", "RLVR & Agentic", "Eval & Flywheel", "Inference & Serving", "Safety & Interp",
      "Multimodal", "Kernels & Hardware", "Memory & Agentic RAG", "Compression & Merging",
    ];

    openModal(
      isEdit ? "编辑学习节点与复盘笔记" : "新增全栈学习节点",
      '<div class="form-row-4">' +
        '<label>所属赛道<select name="track" class="input-select">' +
          '<option value="pretrain"' + (d.track === "pretrain" ? " selected" : "") + ">① 预训练 & Mid-train [主干]</option>" +
          '<option value="posttrain"' + (d.track === "posttrain" ? " selected" : "") + ">② 后训练 & RL [主干]</option>" +
          '<option value="eval_infer"' + (d.track === "eval_infer" ? " selected" : "") + ">③ 评测 · 推理 · 沙箱 [主干]</option>" +
          '<option value="frontier_ext"' + (d.track === "frontier_ext" ? " selected" : "") + ">④ 高阶选修 (多模态/算子/记忆/压缩)</option>" +
        "</select></label>" +
        '<label>阶段 (1-4)<select name="stage" class="input-select">' +
          [1, 2, 3, 4].map(function (s) {
            return '<option value="' + s + '"' + (Number(d.stage) === s ? " selected" : "") + ">Stage " + s + "</option>";
          }).join("") +
        "</select></label>" +
        '<label>能力支柱<select name="pillar" class="input-select">' +
          pillars.map(function (p) {
            return '<option value="' + p + '"' + (d.pillar === p ? " selected" : "") + ">" + p + "</option>";
          }).join("") +
        "</select></label>" +
        '<label>掌握度 (0-5)<input type="number" name="mastery_level" class="input-text" min="0" max="5" value="' + esc(d.mastery_level) + '" /></label>' +
      "</div>" +
      '<label>学习任务标题 *<input type="text" name="title" class="input-text" required value="' + esc(d.title) + '" /></label>' +
      '<div class="grid-2col">' +
        '<label>核心教材 / 代码库<input type="text" name="resource_name" class="input-text" value="' + esc(d.resource_name) + '" /></label>' +
        '<label>资料链接 (可选)<input type="text" name="resource_url" class="input-text" value="' + esc(d.resource_url) + '" /></label>' +
      "</div>" +
      '<label>闭环产出标准 (Deliverable)<input type="text" name="deliverable" class="input-text" value="' + esc(d.deliverable) + '" /></label>' +
      '<label>状态<select name="status" class="input-select">' +
        '<option value="todo"' + (d.status === "todo" ? " selected" : "") + ">待开始</option>" +
        '<option value="in_progress"' + (d.status === "in_progress" ? " selected" : "") + ">学习中</option>" +
        '<option value="done"' + (d.status === "done" ? " selected" : "") + ">已通关</option>" +
      "</select></label>" +
      '<label>学习心得与踩坑笔记<textarea name="study_notes" class="input-textarea">' + esc(d.study_notes) + "</textarea></label>",
      async function (formData) {
        if (isEdit) {
          await api("/api/roadmap/" + d.id, { method: "PUT", body: JSON.stringify(formData) });
          toast("学习节点已保存");
        } else {
          await api("/api/roadmap", { method: "POST", body: JSON.stringify(formData) });
          toast("已新增学习节点");
        }
        loadRoadmap();
        refreshDashboard();
      }
    );
  }

  /* ---------------- 2. 6-Dimension Tech Reports Matrix ---------------- */
  async function loadReports() {
    const q = document.getElementById("reportSearchInput").value.trim();
    const tier = document.getElementById("reportTierFilter").value;
    const params = [];
    if (state.globalTrack) params.push("track=" + encodeURIComponent(state.globalTrack));
    if (tier) params.push("openness_tier=" + encodeURIComponent(tier));
    if (q) params.push("q=" + encodeURIComponent(q));
    const qs = params.length ? "?" + params.join("&") : "";
    const res = await api("/api/reports" + qs);
    state.reports = res.items;

    if (state.selectedMatrixIds.size === 0 && state.reports.length) {
      state.reports.slice(0, 5).forEach(function (r) { state.selectedMatrixIds.add(r.id); });
    }
    renderReports();
  }

  function renderReports() {
    const cardsEl = document.getElementById("reportsCardsView");
    const matrixEl = document.getElementById("reportsMatrixView");
    const tierBadges = {
      "Fully-Open": { text: "100% 全透明开源", cls: "tag-green" },
      "Open-Weights-Report": { text: "开放权重技术报告", cls: "tag-blue" },
      "Closed-System-Card": { text: "闭源 System/Model Card 反向解读", cls: "tag-amber" },
    };

    if (state.reportViewMode === "cards") {
      cardsEl.classList.remove("hidden");
      matrixEl.classList.add("hidden");

      if (!state.reports.length) {
        cardsEl.innerHTML = '<div class="card muted-text">未找到匹配的精读报告。</div>';
        return;
      }

      cardsEl.innerHTML = state.reports.map(function (rep) {
        const tb = tierBadges[rep.openness_tier] || tierBadges["Open-Weights-Report"];
        const isPost = rep.track === "posttrain";
        return (
          '<div class="report-card">' +
          '<div class="report-card-top">' +
          "<div>" +
          '<div style="display:flex;gap:8px;align-items:center;margin-bottom:6px;flex-wrap:wrap">' +
            trackBadge(rep.track) +
            '<span class="tag tag-purple">' + esc(rep.model_family) + "</span>" +
            '<span class="tag ' + tb.cls + '">' + tb.text + "</span>" +
            '<span class="muted-text">' + esc(rep.organization) + " · " + esc(rep.release_period) + "</span>" +
          "</div>" +
          '<h3 style="font-size:16.5px;color:#fff">' + esc(rep.report_title) + "</h3>" +
          "</div>" +
          '<div style="display:flex;gap:8px">' +
            '<button class="btn btn-sm js-rep-edit" data-id="' + rep.id + '">编辑 6 维卡片</button>' +
            '<button class="btn btn-sm btn-danger js-rep-del" data-id="' + rep.id + '">删除</button>' +
          "</div>" +
          "</div>" +
          '<div class="dims-grid">' +
            '<div class="dim-box"><div class="dim-box-title">01 · ' + (isPost ? "算法范式 (SFT / DPO / GRPO / 架构)" : "架构与机制创新") + '</div><div class="dim-box-body">' + esc(rep.dim_architecture) + "</div></div>" +
            '<div class="dim-box"><div class="dim-box-title">02 · ' + (isPost ? "轨迹构造与可验证奖励工程" : "数据管线与合成配比") + '</div><div class="dim-box-body">' + esc(rep.dim_data_pipeline) + "</div></div>" +
            '<div class="dim-box"><div class="dim-box-title">03 · ' + (isPost ? "KL / Clip-Higher 稳定性与防熵崩" : "优化器、低精度与训练稳定性") + '</div><div class="dim-box-body">' + esc(rep.dim_optimization_precision) + "</div></div>" +
            '<div class="dim-box"><div class="dim-box-title">04 · ' + (isPost ? "训推解耦系统与 Rollout 采样吞吐" : "分布式并行、KV 压缩与吞吐") + '</div><div class="dim-box-body">' + esc(rep.dim_distributed_infra) + "</div></div>" +
            '<div class="dim-box"><div class="dim-box-title">05 · ' + (isPost ? "冷启动衔接与在线策略蒸馏" : "Mid-training、长上下文与衔接") + '</div><div class="dim-box-body">' + esc(rep.dim_mid_training) + "</div></div>" +
            '<div class="dim-box"><div class="dim-box-title">06 · 核心结论与单卡 (H20/P800) 复现启发</div><div class="dim-box-body">' + esc(rep.dim_takeaways) + "</div></div>" +
          "</div>" +
          "</div>"
        );
      }).join("");

      cardsEl.querySelectorAll(".js-rep-edit").forEach(function (btn) {
        btn.addEventListener("click", function () {
          const rep = state.reports.find(function (r) { return r.id === Number(btn.dataset.id); });
          if (rep) openReportModal(rep);
        });
      });

      cardsEl.querySelectorAll(".js-rep-del").forEach(function (btn) {
        btn.addEventListener("click", async function () {
          if (!confirm("确认删除这篇 6 维精读报告？")) return;
          await api("/api/reports/" + Number(btn.dataset.id), { method: "DELETE" });
          toast("已删除技术报告卡片");
          loadReports();
          refreshDashboard();
        });
      });
    } else {
      cardsEl.classList.add("hidden");
      matrixEl.classList.remove("hidden");

      const selectorHtml =
        '<div class="matrix-selector"><span class="muted-text" style="align-self:center">勾选参与横向对比的报告：</span>' +
        state.reports.map(function (r) {
          const checked = state.selectedMatrixIds.has(r.id) ? "checked" : "";
          return (
            '<label style="display:inline-flex;align-items:center;gap:5px;cursor:pointer;font-size:13px">' +
            '<input type="checkbox" class="js-matrix-chk" data-id="' + r.id + '" ' + checked + " /> " +
            esc(r.model_family) +
            "</label>"
          );
        }).join("") +
        "</div>";

      const chosen = state.reports.filter(function (r) { return state.selectedMatrixIds.has(r.id); });
      if (!chosen.length) {
        matrixEl.innerHTML = selectorHtml + '<div class="muted-text">请至少勾选 1 篇技术报告进行对比。</div>';
      } else {
        const dims = [
          { key: "dim_architecture", label: "01 · 架构 / 算法范式" },
          { key: "dim_data_pipeline", label: "02 · 数据与可验证奖励" },
          { key: "dim_optimization_precision", label: "03 · 优化与防坍塌稳定性" },
          { key: "dim_distributed_infra", label: "04 · 训推系统与采样吞吐" },
          { key: "dim_mid_training", label: "05 · 阶段衔接与在线蒸馏" },
          { key: "dim_takeaways", label: "06 · 单卡可复现启发" },
        ];
        const headCols = chosen.map(function (r) {
          return "<th>" + trackBadge(r.track) + "<div style='margin-top:4px'>" + esc(r.model_family) + "</div><div class='muted-text'>" + esc(r.organization) + "</div></th>";
        }).join("");
        const bodyRows = dims.map(function (dim) {
          const tds = chosen.map(function (r) {
            return '<td style="white-space:pre-line">' + esc(r[dim.key]) + "</td>";
          }).join("");
          return "<tr><td class='matrix-dim-col'>" + esc(dim.label) + "</td>" + tds + "</tr>";
        }).join("");

        matrixEl.innerHTML =
          selectorHtml +
          '<table class="matrix-table"><thead><tr><th class="matrix-dim-col">拆解维度</th>' +
          headCols + "</tr></thead><tbody>" + bodyRows + "</tbody></table>";
      }

      matrixEl.querySelectorAll(".js-matrix-chk").forEach(function (chk) {
        chk.addEventListener("change", function () {
          const id = Number(chk.dataset.id);
          if (chk.checked) state.selectedMatrixIds.add(id);
          else state.selectedMatrixIds.delete(id);
          renderReports();
        });
      });
    }
  }

  function openReportModal(rep) {
    const isEdit = Boolean(rep && rep.id);
    const d = rep || {
      track: state.globalTrack || "posttrain",
      model_family: "",
      report_title: "",
      organization: "",
      release_period: "2026",
      openness_tier: "Fully-Open",
      source_url: "",
      reading_status: "completed",
      dim_architecture: "",
      dim_data_pipeline: "",
      dim_optimization_precision: "",
      dim_distributed_infra: "",
      dim_mid_training: "",
      dim_takeaways: "",
    };

    openModal(
      isEdit ? "编辑 6 维技术报告拆解卡片" : "新建全栈 6 维技术报告拆解",
      '<div class="form-row-3">' +
        '<label>所属赛道<select name="track" class="input-select">' +
          '<option value="pretrain"' + (d.track === "pretrain" ? " selected" : "") + ">① 预训练 & Mid-train [主干]</option>" +
          '<option value="posttrain"' + (d.track === "posttrain" ? " selected" : "") + ">② 后训练 & RL [主干]</option>" +
          '<option value="eval_infer"' + (d.track === "eval_infer" ? " selected" : "") + ">③ 评测 · 推理 · 沙箱 [主干]</option>" +
          '<option value="frontier_ext"' + (d.track === "frontier_ext" ? " selected" : "") + ">④ 高阶选修 (多模态/算子/记忆/压缩)</option>" +
        "</select></label>" +
        '<label>模型 / 算法体系名称 *<input type="text" name="model_family" class="input-text" required value="' + esc(d.model_family) + '" /></label>' +
        '<label>研发机构<input type="text" name="organization" class="input-text" value="' + esc(d.organization) + '" /></label>' +
      "</div>" +
      '<label>技术报告 / 论文标题 *<input type="text" name="report_title" class="input-text" required value="' + esc(d.report_title) + '" /></label>' +
      '<div class="form-row-3">' +
        '<label>开放层级<select name="openness_tier" class="input-select">' +
          '<option value="Fully-Open"' + (d.openness_tier === "Fully-Open" ? " selected" : "") + ">100% 全透明开源</option>" +
          '<option value="Open-Weights-Report"' + (d.openness_tier === "Open-Weights-Report" ? " selected" : "") + ">开放权重技术报告</option>" +
          '<option value="Closed-System-Card"' + (d.openness_tier === "Closed-System-Card" ? " selected" : "") + ">闭源 System/Model Card</option>" +
        "</select></label>" +
        '<label>发布时间<input type="text" name="release_period" class="input-text" value="' + esc(d.release_period) + '" /></label>' +
        '<label>原文链接<input type="text" name="source_url" class="input-text" value="' + esc(d.source_url) + '" /></label>' +
      "</div>" +
      '<label>01 · 架构 / 算法核心范式 (如 Attention/MoE 或 GRPO/DPO/PagedAttention)<textarea name="dim_architecture" class="input-textarea">' + esc(d.dim_architecture) + "</textarea></label>" +
      '<label>02 · 数据管线与可验证奖励工程<textarea name="dim_data_pipeline" class="input-textarea">' + esc(d.dim_data_pipeline) + "</textarea></label>" +
      '<label>03 · 优化器、精度、KL/Clip 稳定性与防坍塌<textarea name="dim_optimization_precision" class="input-textarea">' + esc(d.dim_optimization_precision) + "</textarea></label>" +
      '<label>04 · 训推系统协同 (5D并行 或 vLLM+FSDP Rollout / 量化)<textarea name="dim_distributed_infra" class="input-textarea">' + esc(d.dim_distributed_infra) + "</textarea></label>" +
      '<label>05 · 跨阶段衔接 (Mid-training / 冷启动 / 在线策略蒸馏)<textarea name="dim_mid_training" class="input-textarea">' + esc(d.dim_mid_training) + "</textarea></label>" +
      '<label>06 · 核心评测结论与单卡 (H20/P800) 可复现启发<textarea name="dim_takeaways" class="input-textarea">' + esc(d.dim_takeaways) + "</textarea></label>",
      async function (formData) {
        if (isEdit) {
          await api("/api/reports/" + d.id, { method: "PUT", body: JSON.stringify(formData) });
          toast("6 维精读卡片已更新");
        } else {
          const created = await api("/api/reports", { method: "POST", body: JSON.stringify(formData) });
          state.selectedMatrixIds.add(created.id);
          toast("已新增 6 维精读卡片");
        }
        loadReports();
        refreshDashboard();
      }
    );
  }

  /* ---------------- 3. High-Signal Tracking Inbox ---------------- */
  async function loadSignals() {
    const params = [];
    if (state.globalTrack) params.push("track=" + encodeURIComponent(state.globalTrack));
    if (state.signalStatus) params.push("triage_status=" + encodeURIComponent(state.signalStatus));
    const qs = params.length ? "?" + params.join("&") : "";
    const res = await api("/api/signals" + qs);
    state.signals = res.items;
    renderSignals();
  }

  function renderSignals() {
    const container = document.getElementById("signalsContainer");
    if (!state.signals.length) {
      container.innerHTML = '<div class="card muted-text">当前筛选条件下暂无追踪信号。</div>';
      return;
    }

    const statusBadge = {
      inbox: { text: "待分拣", cls: "tag-amber" },
      reading: { text: "研读中", cls: "tag-blue" },
      promoted: { text: "已闭环转化", cls: "tag-green" },
    };

    container.innerHTML = state.signals.map(function (sig) {
      const sb = statusBadge[sig.triage_status] || statusBadge.inbox;
      const linkHtml = sig.url
        ? '<a href="' + esc(sig.url) + '" target="_blank" style="color:#7eb0ff">' + esc(sig.source_type) + " ↗</a>"
        : esc(sig.source_type);

      return (
        '<div class="signal-card">' +
        '<div style="flex:1">' +
        '<div style="display:flex;gap:8px;align-items:center;margin-bottom:6px;flex-wrap:wrap">' +
          trackBadge(sig.track) +
          '<span class="tag ' + sb.cls + '">' + sb.text + "</span>" +
          '<span class="tag tag-purple">' + esc(sig.topic_tag) + "</span>" +
          '<span class="tag tag-blue">信噪分 ' + sig.signal_score + "/5</span>" +
          '<span class="muted-text">' + linkHtml + " · " + esc(sig.source_org) + " · " + esc(sig.published_date) + "</span>" +
        "</div>" +
        '<h4 style="font-size:15px;color:#fff;margin-bottom:6px">' + esc(sig.title) + "</h4>" +
        '<p style="font-size:13px;color:var(--text-sub)"><strong>核心信号提炼：</strong>' + esc(sig.core_signal) + "</p>" +
        "</div>" +
        '<div class="signal-actions">' +
          '<button class="btn btn-sm btn-success js-sig-to-rep" data-id="' + sig.id + '">晋升为 6 维精读卡片 →</button>' +
          '<button class="btn btn-sm btn-amber js-sig-to-exp" data-id="' + sig.id + '">转化为单卡实验计划 →</button>' +
          '<div style="display:flex;gap:6px">' +
            '<button class="btn btn-sm js-sig-reading" data-id="' + sig.id + '" style="flex:1">标为在读</button>' +
            '<button class="btn btn-sm btn-danger js-sig-del" data-id="' + sig.id + '">删除</button>' +
          "</div>" +
        "</div>" +
        "</div>"
      );
    }).join("");

    container.querySelectorAll(".js-sig-to-rep").forEach(function (btn) {
      btn.addEventListener("click", async function () {
        const res = await api("/api/signals/" + Number(btn.dataset.id) + "/promote-report", { method: "POST" });
        toast("已晋升为 6 维精读草稿！");
        await refreshDashboard();
        switchTab("reports");
        await loadReports();
        openReportModal(res.report);
      });
    });

    container.querySelectorAll(".js-sig-to-exp").forEach(function (btn) {
      btn.addEventListener("click", async function () {
        const res = await api("/api/signals/" + Number(btn.dataset.id) + "/promote-experiment", { method: "POST" });
        toast("已生成单卡实验计划 " + res.experiment.exp_code + "！");
        await refreshDashboard();
        switchTab("lab");
      });
    });

    container.querySelectorAll(".js-sig-reading").forEach(function (btn) {
      btn.addEventListener("click", async function () {
        await api("/api/signals/" + Number(btn.dataset.id), {
          method: "PUT",
          body: JSON.stringify({ triage_status: "reading" }),
        });
        toast("已标记为研读中");
        loadSignals();
        refreshDashboard();
      });
    });

    container.querySelectorAll(".js-sig-del").forEach(function (btn) {
      btn.addEventListener("click", async function () {
        if (!confirm("确认删除该追踪信号？")) return;
        await api("/api/signals/" + Number(btn.dataset.id), { method: "DELETE" });
        toast("已删除信号");
        loadSignals();
        refreshDashboard();
      });
    });
  }

  function openSignalModal() {
    const defTrack = state.globalTrack || "posttrain";
    openModal(
      "录入全栈高信噪比前沿信号",
      '<div class="form-row-3">' +
        '<label>所属赛道<select name="track" class="input-select">' +
          '<option value="pretrain"' + (defTrack === "pretrain" ? " selected" : "") + ">① 预训练 & Mid-train [主干]</option>" +
          '<option value="posttrain"' + (defTrack === "posttrain" ? " selected" : "") + ">② 后训练 & RL [主干]</option>" +
          '<option value="eval_infer"' + (defTrack === "eval_infer" ? " selected" : "") + ">③ 评测 · 推理 · 沙箱 [主干]</option>" +
          '<option value="frontier_ext"' + (defTrack === "frontier_ext" ? " selected" : "") + ">④ 高阶选修 (多模态/算子/记忆/压缩)</option>" +
        "</select></label>" +
        '<label>来源渠道<select name="source_type" class="input-select">' +
          '<option value="arXiv">arXiv</option>' +
          '<option value="Open-Tech-Report">开源技术报告</option>' +
          '<option value="System-Card">闭源 System Card</option>' +
          '<option value="MLSys/Conf">MLSys / 顶会</option>' +
          '<option value="Tech-Blog">工程团队博客</option>' +
        "</select></label>" +
        '<label>主题标签<input type="text" name="topic_tag" class="input-text" value="GRPO / RLVR" /></label>' +
      "</div>" +
      '<label>论文 / 报告标题 *<input type="text" name="title" class="input-text" required /></label>' +
      '<div class="form-row-3">' +
        '<label>发布团队<input type="text" name="source_org" class="input-text" placeholder="如 DeepSeek / AI2" /></label>' +
        '<label>链接 URL<input type="text" name="url" class="input-text" /></label>' +
        '<label>信噪分 (1-5)<input type="number" name="signal_score" class="input-text" min="1" max="5" value="5" /></label>' +
      "</div>" +
      '<label>一句话核心技术信号提炼 *<textarea name="core_signal" class="input-textarea" required></textarea></label>',
      async function (formData) {
        await api("/api/signals", { method: "POST", body: JSON.stringify(formData) });
        toast("新前沿信号已进入追踪池");
        loadSignals();
        refreshDashboard();
      }
    );
  }

  /* ---------------- 4. Dual-Mode Calculator & Experiments ---------------- */
  function setCalcMode(mode) {
    state.calcMode = mode;
    document.getElementById("calcModePost").classList.toggle("active", mode === "post");
    document.getElementById("calcModePre").classList.toggle("active", mode === "pre");
    document.getElementById("postCalcPanel").classList.toggle("hidden", mode !== "post");
    document.getElementById("preCalcPanel").classList.toggle("hidden", mode !== "pre");
    if (mode === "post") runPostCalculator();
    else runPreCalculator();
  }

  async function runPostCalculator() {
    const payload = {
      algo: document.getElementById("postAlgo").value,
      tuning_mode: document.getElementById("postTuningMode").value,
      model_params_b: Number(document.getElementById("postModelB").value) || 4.0,
      hw_preset: document.getElementById("postHwPreset").value,
      num_prompts: Number(document.getElementById("postPrompts").value) || 1500,
      group_size: Number(document.getElementById("postGroupG").value) || 8,
      max_seq_len: Number(document.getElementById("postMaxSeq").value) || 4096,
      rollout_batch_prompts: 8,
    };
    const res = await api("/api/calculator/posttrain", {
      method: "POST",
      body: JSON.stringify(payload),
    });
    state.lastPostCalc = { input: payload, output: res };

    const b = res.vram_breakdown_gb;
    const tot = Math.max(0.1, res.vram_per_gpu_gb);
    const pct = function (v) { return Math.max(2, Math.round((v / tot) * 100)); };
    const vramColor = res.fit_96gb ? "var(--accent-green)" : "var(--accent-red)";

    const vramLimit = res.card_vram_limit_gb || 96;
    const costBadge = res.est_cost_cny > 0 ? (" · 预计花费 ~¥" + res.est_cost_cny) : " · 公司借卡 ¥0";

    document.getElementById("postCalcResultBox").innerHTML =
      '<div class="calc-kpi-grid">' +
        '<div class="calc-kpi"><div class="calc-kpi-label">预估总耗时 & 费用</div><div class="calc-kpi-val">' + res.total_hours + "h" + costBadge + "</div></div>" +
        '<div class="calc-kpi"><div class="calc-kpi-label">采样 vs 更新耗时拆分</div><div class="calc-kpi-val" style="font-size:13.5px">采样 ' + res.rollout_hours + "h (" + res.rollout_share_pct + "%) / 更新 " + res.update_hours + "h</div></div>" +
        '<div class="calc-kpi"><div class="calc-kpi-label">' + vramLimit + 'GB 单卡峰值显存</div><div class="calc-kpi-val" style="color:' + vramColor + '">' + res.vram_per_gpu_gb + " GB</div></div>" +
      "</div>" +
      "<div>" +
        '<div style="display:flex;justify-content:space-between;font-size:12px"><span>后训练显存账本 (' + esc(res.algo) + " · " + esc(res.tuning_mode) + ')</span><span>总采样/训练量 ' + res.total_tokens_m + "M Tokens</span></div>" +
        '<div class="vram-bar">' +
          '<div style="width:' + pct(b.policy_weights) + '%;background:#4f8cff" title="Policy权重"></div>' +
          (b.ref_weights > 0 ? '<div style="width:' + pct(b.ref_weights) + '%;background:#f87171" title="Reference模型权重"></div>' : "") +
          '<div style="width:' + pct(b.gradients_and_opt) + '%;background:#f5b041" title="梯度与优化器"></div>' +
          '<div style="width:' + pct(b.kv_cache_and_act) + '%;background:#2dd4a7" title="Rollout KV Cache 与激活"></div>' +
          '<div style="width:' + pct(b.runtime_overhead) + '%;background:#64748b" title="框架开销"></div>' +
        "</div>" +
        '<div class="vram-legend">' +
          "<span><b style='color:#4f8cff'>■</b> 策略权重 " + b.policy_weights + "G</span>" +
          "<span><b style='color:#f87171'>■</b> 参考模型 " + b.ref_weights + "G</span>" +
          "<span><b style='color:#f5b041'>■</b> 梯度+优化器 " + b.gradients_and_opt + "G</span>" +
          "<span><b style='color:#2dd4a7'>■</b> KV Cache+激活 " + b.kv_cache_and_act + "G</span>" +
        "</div>" +
      "</div>" +
      '<div style="font-size:12.5px;padding:8px 10px;background:var(--bg-card);border-radius:6px;border-left:3px solid ' + vramColor + '">' +
        "<strong>选卡与调优诊断：</strong>" + esc(res.diagnosis) +
      "</div>";
  }

  async function runPreCalculator() {
    const seqPreset = document.getElementById("calcSeqPreset").value.split("x");
    const payload = {
      total_params_m: Number(document.getElementById("calcTotalParams").value) || 60,
      active_params_m: Number(document.getElementById("calcActiveParams").value) || 60,
      tokens_b: Number(document.getElementById("calcTokensB").value) || 0.6,
      precision: document.getElementById("calcPrecision").value,
      optimizer: document.getElementById("calcOptimizer").value,
      zero_stage: Number(document.getElementById("calcZero").value),
      num_gpus: Number(document.getElementById("calcNumGpus").value) || 1,
      gpu_peak_tflops: Number(document.getElementById("calcGpuPeak").value) || 148,
      mfu_pct: Number(document.getElementById("calcMfu").value) || 45,
      micro_batch: Number(seqPreset[0]),
      seq_len: Number(seqPreset[1]),
      activation_checkpointing: true,
    };

    const res = await api("/api/calculator/estimate", {
      method: "POST",
      body: JSON.stringify(payload),
    });
    state.lastPreCalc = { input: payload, output: res };

    const b = res.vram_breakdown_gb;
    const totalVram = Math.max(0.1, res.vram_per_gpu_gb);
    const pct = function (v) { return Math.max(2, Math.round((v / totalVram) * 100)); };

    const peakSelect = document.getElementById("calcGpuPeak");
    const selOpt = peakSelect.options[peakSelect.selectedIndex];
    const cardVramLimit = Number((selOpt && selOpt.dataset.vram) || 96);
    const cardPricePerHour = Number((selOpt && selOpt.dataset.price) || 0);
    const estCostCny = (res.wall_hours * payload.num_gpus * cardPricePerHour).toFixed(1);
    const fitCard = res.vram_per_gpu_gb <= (cardVramLimit - 1.5);
    const vramCol = fitCard ? "var(--accent-green)" : "var(--accent-red)";
    const costStr = cardPricePerHour > 0 ? (" · 租卡约 ¥" + estCostCny) : " · 公司借卡 ¥0";
    const oomTip = fitCard
      ? ("单卡 " + res.vram_per_gpu_gb + " GB ≤ " + cardVramLimit + " GB 上限，可稳定运行！")
      : ("警告：单卡需 " + res.vram_per_gpu_gb + " GB > " + cardVramLimit + " GB 必爆显存(OOM)！请将『ZeRO / FSDP 分片』切至 ZeRO-2 或 ZeRO-3(FSDP)，或增加 GPU 数量！");

    document.getElementById("calcResultBox").innerHTML =
      '<div class="calc-kpi-grid">' +
        '<div class="calc-kpi"><div class="calc-kpi-label">总训练算力 (6·N_act·D)</div><div class="calc-kpi-val">' + esc(res.total_flops_sci) + "</div></div>" +
        '<div class="calc-kpi"><div class="calc-kpi-label">预估耗时 & 租卡预算</div><div class="calc-kpi-val">' + res.wall_hours + "h" + costStr + "</div></div>" +
        '<div class="calc-kpi"><div class="calc-kpi-label">单卡显存峰值 (限 ' + cardVramLimit + 'G)</div><div class="calc-kpi-val" style="color:' + vramCol + '">' + res.vram_per_gpu_gb + " GB</div></div>" +
      "</div>" +
      "<div>" +
        '<div style="display:flex;justify-content:space-between;font-size:12px"><span>单卡显存切分账本 (' + payload.num_gpus + "卡 · ZeRO-" + payload.zero_stage + ')</span><span>总计 ' + res.gpu_hours + " GPU·Hours</span></div>" +
        '<div class="vram-bar">' +
          '<div style="width:' + pct(b.weights) + '%;background:#4f8cff"></div>' +
          '<div style="width:' + pct(b.gradients) + '%;background:#a78bfa"></div>' +
          '<div style="width:' + pct(b.optimizer_states) + '%;background:#f5b041"></div>' +
          '<div style="width:' + pct(b.activations) + '%;background:#2dd4a7"></div>' +
          '<div style="width:' + pct(b.runtime_overhead) + '%;background:#64748b"></div>' +
        "</div>" +
        '<div class="vram-legend">' +
          "<span><b style='color:#4f8cff'>■</b> 权重 " + b.weights + "G</span>" +
          "<span><b style='color:#a78bfa'>■</b> 梯度 " + b.gradients + "G</span>" +
          "<span><b style='color:#f5b041'>■</b> 优化器 " + b.optimizer_states + "G</span>" +
          "<span><b style='color:#2dd4a7'>■</b> 激活 " + b.activations + "G</span>" +
        "</div>" +
      "</div>" +
      '<div style="font-size:12.5px;padding:8px 10px;background:var(--bg-card);border-radius:6px;border-left:3px solid ' + vramCol + ';margin-bottom:6px">' +
        "<strong>显存与多卡切分诊断：</strong>" + esc(oomTip) +
      "</div>" +
      '<div style="font-size:12.5px;padding:8px 10px;background:var(--bg-card);border-radius:6px;border-left:3px solid var(--primary)">' +
        "<strong>数据/参数比 (" + res.tokens_per_active_param + "x)：</strong>" + esc(res.scaling_regime) +
      "</div>";
  }

  async function loadExperiments() {
    const qs = state.globalTrack ? ("?track=" + encodeURIComponent(state.globalTrack)) : "";
    const res = await api("/api/experiments" + qs);
    state.experiments = res.items;
    renderExperiments();
  }

  function renderExperiments() {
    const container = document.getElementById("experimentsContainer");
    const statusMap = {
      planned: { text: "计划待跑", cls: "tag-blue" },
      running: { text: "运行中", cls: "tag-purple" },
      completed: { text: "已完成验证", cls: "tag-green" },
      pitfall_logged: { text: "踩坑已复盘", cls: "tag-amber" },
    };

    container.innerHTML = state.experiments.map(function (exp) {
      const st = statusMap[exp.status] || statusMap.planned;
      const metricLabel = exp.track === "posttrain" ? "Val Loss / 平均 Reward" : "Val Loss";
      return (
        '<div class="exp-card">' +
        '<div style="display:flex;justify-content:space-between;align-items:flex-start;gap:10px">' +
        "<div>" +
        '<div style="display:flex;gap:8px;align-items:center;margin-bottom:5px;flex-wrap:wrap">' +
          trackBadge(exp.track) +
          '<span class="tag tag-purple">' + esc(exp.exp_code) + "</span>" +
          '<span class="tag ' + st.cls + '">' + st.text + "</span>" +
        "</div>" +
        '<h4 style="font-size:15px;color:#fff">' + esc(exp.title) + "</h4>" +
        "</div>" +
        '<div style="display:flex;gap:6px;flex-wrap:wrap;justify-content:flex-end">' +
          '<button class="btn btn-sm ' + (exp.metrics_json ? "btn-success" : "btn-ghost") + ' js-exp-curve" data-id="' + exp.id + '">' +
            (exp.metrics_json ? "训练曲线 📈" : "导入曲线 📈") +
          "</button>" +
          '<button class="btn btn-sm js-exp-edit" data-id="' + exp.id + '">编辑/复盘</button>' +
          '<button class="btn btn-sm btn-danger js-exp-del" data-id="' + exp.id + '">删除</button>' +
        "</div>" +
        "</div>" +
        '<div style="font-size:12.5px;color:var(--text-sub)">' +
          "<strong>配置：</strong>" + exp.model_params_m + "M 参数 · " + esc(exp.optimizer_spec) + " · " + esc(exp.hardware_spec) +
        "</div>" +
        '<div style="font-size:12.5px;color:var(--text-sub)">' +
          "<strong>预算与指标：</strong>" + esc(exp.est_flops || "-") + " · 显存 ~" + (exp.est_vram_gb || "-") + " GB · " +
          "<strong>" + metricLabel + ":</strong> " + (exp.val_loss !== null ? exp.val_loss : "待测") + " · " +
          "<strong>MFU/吞吐:</strong> " + (exp.achieved_mfu !== null ? exp.achieved_mfu + "%" : "待测") +
        "</div>" +
        '<div style="font-size:13px"><strong>核心假设：</strong>' + esc(exp.hypothesis) + "</div>" +
        (exp.pitfall_postmortem ? '<div class="pitfall-box"><strong>踩坑与稳定性复盘：</strong>' + esc(exp.pitfall_postmortem) + "</div>" : "") +
        (exp.conclusion ? '<div class="conclusion-box"><strong>实验结论：</strong>' + esc(exp.conclusion) + "</div>" : "") +
        "</div>"
      );
    }).join("");

    container.querySelectorAll(".js-exp-curve").forEach(function (btn) {
      btn.addEventListener("click", function () {
        const exp = state.experiments.find(function (e) { return e.id === Number(btn.dataset.id); });
        if (exp) openCurveModal(exp);
      });
    });

    container.querySelectorAll(".js-exp-edit").forEach(function (btn) {
      btn.addEventListener("click", function () {
        const exp = state.experiments.find(function (e) { return e.id === Number(btn.dataset.id); });
        if (exp) openExperimentModal(exp);
      });
    });

    container.querySelectorAll(".js-exp-del").forEach(function (btn) {
      btn.addEventListener("click", async function () {
        if (!confirm("确认删除该实验记录？")) return;
        await api("/api/experiments/" + Number(btn.dataset.id), { method: "DELETE" });
        toast("已删除实验记录");
        loadExperiments();
        refreshDashboard();
      });
    });
  }

  function openExperimentModal(exp) {
    const isEdit = Boolean(exp && exp.id);
    const d = exp || {
      track: state.globalTrack || "posttrain",
      title: "",
      stage: 2,
      hypothesis: "",
      model_params_m: 1500,
      active_params_m: 1500,
      tokens_b: 0.05,
      architecture_spec: "Qwen3 / OLMo Base",
      optimizer_spec: "GRPO (G=8, Clip-Higher)",
      precision_spec: "BF16",
      parallel_spec: "Single 96GB Card",
      hardware_spec: "1x H20 96GB",
      est_flops: "",
      est_vram_gb: 20,
      val_loss: "",
      achieved_mfu: "",
      status: "planned",
      pitfall_postmortem: "",
      conclusion: "",
    };

    openModal(
      isEdit ? "更新实验结果与踩坑复盘 (" + d.exp_code + ")" : "新建全栈实验方案",
      '<div class="form-row-3">' +
        '<label>所属赛道<select name="track" class="input-select">' +
          '<option value="pretrain"' + (d.track === "pretrain" ? " selected" : "") + ">① 预训练 & Mid-train [主干]</option>" +
          '<option value="posttrain"' + (d.track === "posttrain" ? " selected" : "") + ">② 后训练 & RL [主干]</option>" +
          '<option value="eval_infer"' + (d.track === "eval_infer" ? " selected" : "") + ">③ 评测 · 推理 · 沙箱 [主干]</option>" +
          '<option value="frontier_ext"' + (d.track === "frontier_ext" ? " selected" : "") + ">④ 高阶选修 (多模态/算子/记忆/压缩)</option>" +
        "</select></label>" +
        '<label>状态<select name="status" class="input-select">' +
          '<option value="planned"' + (d.status === "planned" ? " selected" : "") + ">计划待跑</option>" +
          '<option value="running"' + (d.status === "running" ? " selected" : "") + ">运行中</option>" +
          '<option value="completed"' + (d.status === "completed" ? " selected" : "") + ">已完成验证</option>" +
          '<option value="pitfall_logged"' + (d.status === "pitfall_logged" ? " selected" : "") + ">踩坑复盘</option>" +
        "</select></label>" +
        '<label>硬件规格<input type="text" name="hardware_spec" class="input-text" value="' + esc(d.hardware_spec) + '" /></label>' +
      "</div>" +
      '<label>实验名称 *<input type="text" name="title" class="input-text" required value="' + esc(d.title) + '" /></label>' +
      '<div class="form-row-4">' +
        '<label>模型参数 (M)<input type="number" step="0.1" name="model_params_m" class="input-text" value="' + esc(d.model_params_m) + '" /></label>' +
        '<label>激活参数 (M)<input type="number" step="0.1" name="active_params_m" class="input-text" value="' + esc(d.active_params_m) + '" /></label>' +
        '<label>Val Loss / Reward<input type="number" step="0.001" name="val_loss" class="input-text" value="' + esc(d.val_loss !== null ? d.val_loss : "") + '" /></label>' +
        '<label>实测 MFU (%)<input type="number" step="0.1" name="achieved_mfu" class="input-text" value="' + esc(d.achieved_mfu !== null ? d.achieved_mfu : "") + '" /></label>' +
      "</div>" +
      '<div class="form-row-3">' +
        '<label>模型/框架规格<input type="text" name="architecture_spec" class="input-text" value="' + esc(d.architecture_spec) + '" /></label>' +
        '<label>优化器 / RL 策略<input type="text" name="optimizer_spec" class="input-text" value="' + esc(d.optimizer_spec) + '" /></label>' +
        '<label>训练/采样 Tokens (B)<input type="number" step="0.01" name="tokens_b" class="input-text" value="' + esc(d.tokens_b) + '" /></label>' +
      "</div>" +
      '<input type="hidden" name="precision_spec" value="' + esc(d.precision_spec) + '" />' +
      '<input type="hidden" name="parallel_spec" value="' + esc(d.parallel_spec) + '" />' +
      '<input type="hidden" name="est_flops" value="' + esc(d.est_flops) + '" />' +
      '<input type="hidden" name="est_vram_gb" value="' + esc(d.est_vram_gb) + '" />' +
      '<label>实验核心假设 (Hypothesis)<textarea name="hypothesis" class="input-textarea">' + esc(d.hypothesis) + "</textarea></label>" +
      '<label>踩坑复盘 (Loss Spike / 策略熵崩 / Reward Hacking / 污染排查)<textarea name="pitfall_postmortem" class="input-textarea">' + esc(d.pitfall_postmortem) + "</textarea></label>" +
      '<label>最终结论与可迁移规律<textarea name="conclusion" class="input-textarea">' + esc(d.conclusion) + "</textarea></label>",
      async function (formData) {
        if (isEdit) {
          await api("/api/experiments/" + d.id, { method: "PUT", body: JSON.stringify(formData) });
          toast("实验复盘已更新");
        } else {
          await api("/api/experiments", { method: "POST", body: JSON.stringify(formData) });
          toast("新实验方案已写入数据库");
        }
        loadExperiments();
        refreshDashboard();
      }
    );
  }

  async function exportVault() {
    const res = await api("/api/export", { method: "POST" });
    toast("全栈导出成功！已同步生成 Markdown 知识库与 db_snapshot.json (" + res.file_count + " 个文件)");
    refreshDashboard();
  }

  async function downloadSnapshotFile() {
    const snap = await api("/api/snapshot");
    const blob = new Blob([JSON.stringify(snap, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "llm-full-loop-snapshot-" + new Date().toISOString().slice(0, 10) + ".json";
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
    toast("已下载全量 JSON 数据库备份快照");
  }

  async function restoreFromVaultSnapshot() {
    if (!confirm("将从 knowledge-vault/db_snapshot.json 恢复全量学习进度、笔记、实验曲线与成绩单，确认执行？")) return;
    await api("/api/snapshot/restore", { method: "POST", body: JSON.stringify({}) });
    toast("已从 db_snapshot.json 100% 无损恢复数据库！");
    reloadActiveTab();
  }

  /* ---------------- Pure-SVG Training Dynamics Curve Viewer ---------------- */
  function buildSvgChart(points, xKey, yKey, color, label) {
    const valid = points.filter(function (p) { return typeof p[yKey] === "number" && !isNaN(p[yKey]); });
    if (valid.length < 2) {
      return '<div class="lesson-sec muted-text">指标 `' + esc(yKey) + '` 数据点不足 2 个，暂无折线。</div>';
    }
    const W = 440, H = 185, padL = 46, padR = 16, padT = 18, padB = 28;
    const xs = valid.map(function (p, i) { return typeof p[xKey] === "number" ? p[xKey] : (i + 1); });
    const ys = valid.map(function (p) { return p[yKey]; });
    const minX = Math.min.apply(null, xs), maxX = Math.max.apply(null, xs);
    let minY = Math.min.apply(null, ys), maxY = Math.max.apply(null, ys);
    if (maxY === minY) { maxY += 1; minY -= 1; }
    const spanX = Math.max(1e-6, maxX - minX);
    const spanY = maxY - minY;

    const mapX = function (v) { return padL + ((v - minX) / spanX) * (W - padL - padR); };
    const mapY = function (v) { return H - padB - ((v - minY) / spanY) * (H - padT - padB); };

    const polyPts = valid.map(function (p, i) {
      return mapX(xs[i]).toFixed(1) + "," + mapY(ys[i]).toFixed(1);
    }).join(" ");

    const circles = valid.map(function (p, i) {
      return '<circle cx="' + mapX(xs[i]).toFixed(1) + '" cy="' + mapY(ys[i]).toFixed(1) +
        '" r="3.4" fill="' + color + '"><title>step ' + xs[i] + ": " + ys[i] + "</title></circle>";
    }).join("");

    const midY = (minY + maxY) / 2.0;
    return (
      '<div class="lesson-sec" style="padding:10px 12px">' +
        '<div style="display:flex;justify-content:space-between;font-size:12px;margin-bottom:4px">' +
          '<strong style="color:' + color + '">' + esc(label) + " (" + esc(yKey) + ")</strong>" +
          '<span class="muted-text">起点 ' + ys[0] + " → 终点 " + ys[ys.length - 1] + " (峰值 " + maxY + ")</span>" +
        "</div>" +
        '<svg viewBox="0 0 ' + W + " " + H + '" style="width:100%;height:auto;background:#080d1a;border-radius:6px;border:1px solid var(--border)">' +
          '<line x1="' + padL + '" y1="' + padT + '" x2="' + (W - padR) + '" y2="' + padT + '" stroke="#1e2b4a" stroke-dasharray="3,3" />' +
          '<line x1="' + padL + '" y1="' + ((padT + H - padB) / 2) + '" x2="' + (W - padR) + '" y2="' + ((padT + H - padB) / 2) + '" stroke="#1e2b4a" stroke-dasharray="3,3" />' +
          '<line x1="' + padL + '" y1="' + (H - padB) + '" x2="' + (W - padR) + '" y2="' + (H - padB) + '" stroke="#2c3e6b" />' +
          '<text x="' + (padL - 5) + '" y="' + (padT + 4) + '" fill="#7f93c2" font-size="10" text-anchor="end">' + maxY.toFixed(2) + "</text>" +
          '<text x="' + (padL - 5) + '" y="' + (((padT + H - padB) / 2) + 4) + '" fill="#7f93c2" font-size="10" text-anchor="end">' + midY.toFixed(2) + "</text>" +
          '<text x="' + (padL - 5) + '" y="' + (H - padB + 3) + '" fill="#7f93c2" font-size="10" text-anchor="end">' + minY.toFixed(2) + "</text>" +
          '<text x="' + padL + '" y="' + (H - 8) + '" fill="#7f93c2" font-size="10">step ' + minX + "</text>" +
          '<text x="' + (W - padR) + '" y="' + (H - 8) + '" fill="#7f93c2" font-size="10" text-anchor="end">step ' + maxX + "</text>" +
          '<polyline fill="none" stroke="' + color + '" stroke-width="2.3" points="' + polyPts + '" />' +
          circles +
        "</svg>" +
      "</div>"
    );
  }

  function parseMetricsInput(rawText) {
    const trimmed = (rawText || "").trim();
    if (!trimmed) return [];
    if (trimmed.startswith ? trimmed.startswith("[") : trimmed[0] === "[") {
      return JSON.parse(trimmed);
    }
    return trimmed.split(/\r?\n/).filter(function (ln) { return ln.trim(); }).map(function (ln) {
      return JSON.parse(ln);
    });
  }

  function openCurveModal(exp) {
    let pts = [];
    try {
      pts = exp.metrics_json ? parseMetricsInput(exp.metrics_json) : [];
    } catch (_e) {
      pts = [];
    }

    const metricDefs = [
      { key: "train_loss", label: "训练损失 Train Loss", color: "#4f8cff" },
      { key: "max_attn_logit", label: "注意力最大 Logit (Spike前兆)", color: "#f87171" },
      { key: "grad_norm", label: "梯度范数 Grad Norm", color: "#f5b041" },
      { key: "mfu_pct", label: "算力利用率 MFU (%)", color: "#2dd4a7" },
      { key: "reward", label: "GRPO 可验证平均奖励", color: "#2dd4a7" },
      { key: "exact_acc", label: "推理精确准确率 (%)", color: "#4f8cff" },
      { key: "entropy", label: "策略分布熵 Policy Entropy", color: "#a78bfa" },
      { key: "avg_len", label: "思维链平均生成长度", color: "#f5b041" },
      { key: "vram_gb", label: "单卡峰值显存 (GB · DDP→ZeRO→FSDP)", color: "#4f8cff" },
      { key: "opt_vram_gb", label: "单卡优化器分片显存 (GB)", color: "#f5b041" },
      { key: "comm_ms", label: "单步跨卡通信耗时 (ms)", color: "#a78bfa" },
      { key: "tok_per_sec", label: "集群吞吐 (tokens/s)", color: "#2dd4a7" },
    ];

    const available = metricDefs.filter(function (m) {
      return pts.some(function (p) { return typeof p[m.key] === "number"; });
    });

    // Automatic anomaly diagnosis
    let diagnosisHtml = "";
    const maxLogitPeak = Math.max.apply(null, [0].concat(pts.map(function (p) { return p.max_attn_logit || 0; })));
    const minEntropy = Math.min.apply(null, [99].concat(pts.filter(function (p) { return typeof p.entropy === "number"; }).map(function (p) { return p.entropy; })));
    if (maxLogitPeak > 85) {
      diagnosisHtml = '<div class="pitfall-box"><strong>自动曲线诊断：</strong>检测到 `max_attn_logit` 峰值高达 <b>' + maxLogitPeak + "</b> (>85 危险线) 并引发同步 `grad_norm` 与 `train_loss` 尖峰！开启 `--qk-norm` 后即可压回 <25 安全区间。</div>";
    } else if (minEntropy < 0.12) {
      diagnosisHtml = '<div class="pitfall-box"><strong>自动曲线诊断：</strong>检测到策略熵 `entropy` 跌至 <b>' + minEntropy + "</b> (<0.12)，存在探索停止风险，建议调高 DAPO `--eps-high` 至 0.28！</div>";
    } else if (available.length) {
      diagnosisHtml = '<div class="conclusion-box"><strong>自动曲线诊断：</strong>各监控指标（梯度范数 / 注意力 Logit / 策略熵）均处于健康收敛通道，未见数值发散或熵坍塌。</div>';
    }

    const chartsGrid = available.length
      ? ('<div class="grid-2col">' + available.map(function (m) {
          return buildSvgChart(pts, "step", m.key, m.color, m.label);
        }).join("") + "</div>")
      : '<div class="lesson-sec muted-text">当前实验尚未导入曲线点。借卡跑完 `pretrain.py` 或 `posttrain_grpo.py` 后会自动回传，你也可以在下方直接粘贴 `metrics.jsonl` 内容！</div>';

    const jsonlPreview = pts.map(function (p) { return JSON.stringify(p); }).join("\n");

    openModal(
      "训练动态多指标折线看板 · " + exp.exp_code,
      diagnosisHtml +
      chartsGrid +
      '<label>导入 / 编辑 `metrics.jsonl`（每行一个 JSON 步记录，保存即可实时重绘曲线）' +
        '<textarea name="raw_metrics" class="input-textarea" style="font-family:monospace;font-size:12px;min-height:96px" placeholder=\'{"step": 100, "train_loss": 4.2, "grad_norm": 0.9, "max_attn_logit": 16.5}\'>' +
          esc(jsonlPreview) +
        "</textarea>" +
      "</label>",
      async function (formData) {
        const parsed = parseMetricsInput(formData.raw_metrics);
        await api("/api/experiments/" + exp.id + "/metrics", {
          method: "POST",
          body: JSON.stringify({ records: parsed }),
        });
        toast("训练曲线数据已保存 (" + parsed.length + " 个采样步)！");
        await loadExperiments();
      }
    );
  }

  /* ---------------- 5. Model Evaluation Scorecards & Badcase Flywheel ---------------- */
  async function loadEvaluations() {
    const qs = state.evalStageFilter ? ("?stage_tag=" + encodeURIComponent(state.evalStageFilter)) : "";
    const res = await api("/api/evaluations" + qs);
    state.evaluations = res.items;
    renderEvaluations();
  }

  function fmtMetric(v, suffix, digits) {
    if (v === null || v === undefined || v === "") return '<span class="muted-text">-</span>';
    const d = digits !== undefined ? digits : 1;
    return Number(v).toFixed(d) + (suffix || "");
  }

  function renderEvaluations() {
    const tblWrap = document.getElementById("evalTableWrapper");
    const cardsWrap = document.getElementById("evalCardsWrapper");
    if (!state.evaluations.length) {
      tblWrap.innerHTML = '<div class="muted-text">当前筛选条件下暂无测评成绩单。</div>';
      cardsWrap.innerHTML = "";
      return;
    }

    const stageCls = {
      "Base-Pretrain": "tag-blue",
      "Mid-Training": "tag-purple",
      "SFT": "tag-amber",
      "DPO": "tag-amber",
      "GRPO-RL": "tag-green",
    };

    const rowsHtml = state.evaluations.map(function (ev) {
      const sCls = stageCls[ev.stage_tag] || "tag-blue";
      const contam = Number(ev.decontam_overlap_pct || 0);
      const contamBadge = contam <= 1.5
        ? '<span class="tag tag-green">纯净 ' + contam.toFixed(1) + "%</span>"
        : '<span class="tag tag-red">污染警告 ' + contam.toFixed(1) + "%</span>";
      const p1 = ev.pass_at_1 !== null ? Number(ev.pass_at_1) : 0;
      const pk = ev.pass_at_k !== null ? Number(ev.pass_at_k) : 0;
      return (
        "<tr>" +
          "<td><strong>" + esc(ev.model_name) + "</strong><div class='muted-text'>" + ev.params_m + "M · 关联 " + esc(ev.linked_exp_code || "-") + "</div></td>" +
          '<td><span class="tag ' + sCls + '">' + esc(ev.stage_tag) + "</span></td>" +
          "<td><strong>" + fmtMetric(ev.bpb, "", 3) + "</strong><div class='muted-text'>Loss " + fmtMetric(ev.val_loss, "", 2) + "</div></td>" +
          "<td>" + fmtMetric(ev.mc_acc_pct, "%", 1) + "</td>" +
          "<td>" + fmtMetric(ev.niah_acc_pct, "%", 1) + "</td>" +
          "<td style='min-width:170px'>" +
            "<div><strong>Pass@1: " + fmtMetric(ev.pass_at_1, "%", 1) + "</strong> / <span style='color:var(--accent-green)'>Pass@8: " + fmtMetric(ev.pass_at_k, "%", 1) + "</span></div>" +
            '<div class="vram-bar" style="height:7px;margin-top:4px">' +
              '<div style="width:' + Math.min(100, Math.round(p1)) + '%;background:#4f8cff" title="Pass@1"></div>' +
              '<div style="width:' + Math.max(0, Math.min(100 - Math.round(p1), Math.round(pk - p1))) + '%;background:rgba(45,212,167,0.55)" title="Pass@8 推理潜力空间"></div>' +
            "</div>" +
          "</td>" +
          "<td>" + fmtMetric(ev.maj_at_k, "%", 1) + "</td>" +
          "<td>" + fmtMetric(ev.format_compliance_pct, "%", 1) + "</td>" +
          "<td>" + contamBadge + "</td>" +
        "</tr>"
      );
    }).join("");

    tblWrap.innerHTML =
      '<div style="margin-bottom:10px;font-weight:700;color:#fff">跨阶段定量成绩对比表（蓝色条为单次命中 Pass@1，绿色延伸段为多采样潜力空间 Pass@8）</div>' +
      '<table class="matrix-table">' +
        "<thead><tr>" +
          "<th>模型 Checkpoint</th><th>所处阶段</th><th>BPB (↓越低越强)</th><th>多选似然%</th><th>大海捞针%</th>" +
          "<th>Pass@1 vs Pass@8 (↑)</th><th>Maj@8 投票</th><th>格式遵循%</th><th>13-gram 去污染</th>" +
        "</tr></thead>" +
        "<tbody>" + rowsHtml + "</tbody>" +
      "</table>";

    cardsWrap.innerHTML = state.evaluations.map(function (ev) {
      const sCls = stageCls[ev.stage_tag] || "tag-blue";
      return (
        '<div class="exp-card">' +
          '<div style="display:flex;justify-content:space-between;align-items:flex-start;gap:8px">' +
            "<div>" +
              '<span class="tag ' + sCls + '">' + esc(ev.stage_tag) + '</span> ' +
              '<span class="tag tag-purple">' + esc(ev.linked_exp_code || "独立测评") + "</span>" +
              '<h4 style="color:#fff;margin-top:6px;font-size:15px">' + esc(ev.model_name) + "</h4>" +
            "</div>" +
            '<div style="display:flex;gap:6px;flex-wrap:wrap">' +
              '<button class="btn btn-sm btn-amber js-ev-flywheel" data-id="' + ev.id + '">错题回流至追踪池 →</button>' +
              '<button class="btn btn-sm js-ev-edit" data-id="' + ev.id + '">编辑</button>' +
              '<button class="btn btn-sm btn-danger js-ev-del" data-id="' + ev.id + '">删除</button>' +
            "</div>" +
          "</div>" +
          '<div class="pitfall-box" style="margin-top:4px"><strong>对齐税观察 & 典型错题本 (Badcases)：</strong>' +
            esc(ev.badcase_notes || "暂无错题记录，点击编辑可补充。") +
          "</div>" +
        "</div>"
      );
    }).join("");

    cardsWrap.querySelectorAll(".js-ev-flywheel").forEach(function (btn) {
      btn.addEventListener("click", async function () {
        await api("/api/evaluations/" + Number(btn.dataset.id) + "/flywheel-signal", { method: "POST" });
        toast("已将测评错题诊断回流至『03 · 追踪管道』，可一键转化为下一轮实验！");
        refreshDashboard();
        switchTab("signals");
      });
    });

    cardsWrap.querySelectorAll(".js-ev-edit").forEach(function (btn) {
      btn.addEventListener("click", function () {
        const ev = state.evaluations.find(function (x) { return x.id === Number(btn.dataset.id); });
        if (ev) openEvalModal(ev);
      });
    });

    cardsWrap.querySelectorAll(".js-ev-del").forEach(function (btn) {
      btn.addEventListener("click", async function () {
        if (!confirm("确认删除该测评成绩单？")) return;
        await api("/api/evaluations/" + Number(btn.dataset.id), { method: "DELETE" });
        toast("已删除测评成绩单");
        loadEvaluations();
        refreshDashboard();
      });
    });
  }

  function openEvalModal(ev) {
    const isEdit = Boolean(ev && ev.id);
    const d = ev || {
      model_name: "",
      stage_tag: "GRPO-RL",
      linked_exp_code: "POST-01",
      params_m: 1500,
      val_loss: "",
      bpb: "",
      mc_acc_pct: "",
      niah_acc_pct: "",
      pass_at_1: "",
      pass_at_k: "",
      maj_at_k: "",
      format_compliance_pct: "",
      decontam_overlap_pct: 0.0,
      badcase_notes: "",
    };
    const v = function (x) { return (x !== null && x !== undefined) ? esc(x) : ""; };

    openModal(
      isEdit ? "编辑模型测评成绩单" : "录入模型训后多维测评成绩单",
      '<div class="form-row-3">' +
        '<label>模型 / Checkpoint 名称 *<input type="text" name="model_name" class="input-text" required value="' + v(d.model_name) + '" placeholder="如 Qwen3-1.7B-GRPO-step200" /></label>' +
        '<label>模型所处阶段<select name="stage_tag" class="input-select">' +
          ["Base-Pretrain", "Mid-Training", "SFT", "DPO", "GRPO-RL"].map(function (s) {
            return '<option value="' + s + '"' + (d.stage_tag === s ? " selected" : "") + ">" + s + "</option>";
          }).join("") +
        "</select></label>" +
        '<label>关联实验编号<input type="text" name="linked_exp_code" class="input-text" value="' + v(d.linked_exp_code) + '" placeholder="如 SGPU-01 / POST-01" /></label>' +
      "</div>" +
      '<div class="form-row-4">' +
        '<label>参数量 (M)<input type="number" step="0.1" name="params_m" class="input-text" value="' + v(d.params_m) + '" /></label>' +
        '<label>Val Loss (nats)<input type="number" step="0.001" name="val_loss" class="input-text" value="' + v(d.val_loss) + '" /></label>' +
        '<label>BPB (Bits/Byte ↓)<input type="number" step="0.001" name="bpb" class="input-text" value="' + v(d.bpb) + '" /></label>' +
        '<label>13-gram 污染率 (%)<input type="number" step="0.1" name="decontam_overlap_pct" class="input-text" value="' + v(d.decontam_overlap_pct) + '" /></label>' +
      "</div>" +
      '<div class="form-row-3">' +
        '<label>Base 多选对数似然准确率 (%)<input type="number" step="0.1" name="mc_acc_pct" class="input-text" value="' + v(d.mc_acc_pct) + '" /></label>' +
        '<label>大海捞针长上下文检索 (%)<input type="number" step="0.1" name="niah_acc_pct" class="input-text" value="' + v(d.niah_acc_pct) + '" /></label>' +
        '<label>指令/思维链格式遵循率 (%)<input type="number" step="0.1" name="format_compliance_pct" class="input-text" value="' + v(d.format_compliance_pct) + '" /></label>' +
      "</div>" +
      '<div class="form-row-3">' +
        '<label>单次准确率 Pass@1 (%)<input type="number" step="0.1" name="pass_at_1" class="input-text" value="' + v(d.pass_at_1) + '" /></label>' +
        '<label>潜力上限 Pass@8 (%)<input type="number" step="0.1" name="pass_at_k" class="input-text" value="' + v(d.pass_at_k) + '" /></label>' +
        '<label>多数投票 Maj@8 (%)<input type="number" step="0.1" name="maj_at_k" class="input-text" value="' + v(d.maj_at_k) + '" /></label>' +
      "</div>" +
      '<label>对齐税观察 & 典型错题抽样 (Badcases)<textarea name="badcase_notes" class="input-textarea" placeholder="记录哪些题型还在出错、通用能力是否因微调退化...">' + v(d.badcase_notes) + "</textarea></label>",
      async function (formData) {
        if (isEdit) {
          await api("/api/evaluations/" + d.id, { method: "PUT", body: JSON.stringify(formData) });
          toast("测评成绩单已更新");
        } else {
          await api("/api/evaluations", { method: "POST", body: JSON.stringify(formData) });
          toast("新测评成绩单已入榜");
        }
        loadEvaluations();
        refreshDashboard();
      }
    );
  }

  function openModal(title, innerHtml, onSubmit) {
    const backdrop = document.getElementById("modalBackdrop");
    const form = document.getElementById("modalForm");
    document.getElementById("modalTitle").textContent = title;
    form.innerHTML =
      innerHtml +
      '<div class="modal-footer">' +
      '<button type="button" class="btn btn-ghost" id="modalCancelBtn">取消</button>' +
      '<button type="submit" class="btn btn-primary">保存至 SQLite</button>' +
      "</div>";
    backdrop.classList.remove("hidden");
    document.getElementById("modalCancelBtn").onclick = closeModal;
    form.onsubmit = async function (e) {
      e.preventDefault();
      const fd = new FormData(form);
      const obj = {};
      fd.forEach(function (val, key) { obj[key] = val; });
      await onSubmit(obj);
      closeModal();
    };
  }

  function closeModal() {
    document.getElementById("modalBackdrop").classList.add("hidden");
  }

  function closeReader() {
    document.getElementById("readerBackdrop").classList.add("hidden");
  }

  function renderCodeSlice(codeObj) {
    const viewEl = document.getElementById("readerCodeLines");
    if (!viewEl || !codeObj || !codeObj.lines) return;
    const headerLine =
      '<div style="padding:4px 14px 8px;color:var(--accent-green);font-size:12px;border-bottom:1px solid var(--border);margin-bottom:6px;display:flex;justify-content:space-between;align-items:center">' +
        "<span>文件：" + esc(codeObj.rel_path) + " (第 " + codeObj.start_line + "–" + codeObj.end_line + " 行 / 共 " + codeObj.total_lines + " 行)</span>" +
        '<button class="btn btn-sm btn-ghost" id="btnLoadFullFile" data-file="' + esc(codeObj.file) + '">展开完整文件</button>' +
      "</div>";
    const linesHtml = codeObj.lines.map(function (ln) {
      return '<div class="code-line"><span class="code-ln">' + ln.num + '</span><span class="code-txt">' + esc(ln.text) + "</span></div>";
    }).join("");
    viewEl.innerHTML = headerLine + linesHtml;

    const fullBtn = document.getElementById("btnLoadFullFile");
    if (fullBtn) {
      fullBtn.onclick = async function () {
        const fullCode = await api("/api/source?file=" + encodeURIComponent(fullBtn.dataset.file) + "&start=1&end=9999");
        renderCodeSlice(fullCode);
      };
    }
  }

  async function openStudyReader(roadmapId, preferFile) {
    const data = await api("/api/tutorial/roadmap/" + roadmapId);
    const item = data.item;
    const tut = data.tutorial;

    document.getElementById("readerTitle").textContent = tut.lesson_title;
    document.getElementById("readerSub").textContent = item.stage_name + " · 产出标准：" + item.deliverable;

    const extLinksHtml = (tut.external_links && tut.external_links.length)
      ? (
        '<div style="display:flex;gap:8px;flex-wrap:wrap">' +
        tut.external_links.map(function (lk) {
          return '<a class="btn btn-sm btn-ghost" href="' + esc(lk.url) + '" target="_blank" style="color:#7eb0ff">' + esc(lk.label) + "</a>";
        }).join("") +
        "</div>"
      )
      : "";

    function renderLessonMarkdown(raw) {
      if (!raw) return "";
      const parts = String(raw).split(/```[a-zA-Z0-9_-]*\n?/);
      return parts.map(function (chunk, idx) {
        if (idx % 2 === 1) {
          return '<pre class="cmd-pre" style="margin:8px 0;font-size:12px;line-height:1.45">' + esc(chunk.replace(/\n$/, "")) + "</pre>";
        }
        return esc(chunk)
          .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
          .replace(/`([^`]+)`/g, '<code style="background:rgba(79,140,255,0.14);padding:1px 5px;border-radius:4px;font-family:monospace;color:#9ec5ff">$1</code>')
          .replace(/\n/g, "<br>");
      }).join("");
    }

    const secsHtml = (tut.sections || []).map(function (s) {
      return '<div class="lesson-sec"><h4>' + esc(s.heading) + '</h4><div style="font-size:13.2px;line-height:1.72;color:var(--text-sub)">' + renderLessonMarkdown(s.body) + "</div></div>";
    }).join("");

    const checksHtml = (tut.self_checks || []).map(function (q) {
      return '<li style="margin-bottom:6px;font-size:13px;color:var(--text-sub)">' + esc(q) + "</li>";
    }).join("");

    const tabs = tut.code_tabs || [];
    const tabsHtml = tabs.map(function (t, idx) {
      return (
        '<button type="button" class="chip js-code-tab ' + (idx === 0 && !preferFile ? "active" : "") +
        '" data-file="' + esc(t.file) + '" data-start="' + t.start + '" data-end="' + t.end + '">' +
        esc(t.label) + "</button>"
      );
    }).join("");

    document.getElementById("readerBody").innerHTML =
      '<div class="reader-left">' +
        '<div style="font-size:13.5px;color:var(--text-sub);background:rgba(79,140,255,0.09);border:1px solid rgba(79,140,255,0.3);padding:11px 14px;border-radius:8px">' +
          "<strong>本节导读：</strong>" + esc(tut.overview) +
        "</div>" +
        extLinksHtml +
        secsHtml +
        (tut.commands ? (
          '<div class="lesson-sec"><h4>三、配套终端实操命令</h4><pre class="cmd-pre">' + esc(tut.commands) + "</pre></div>"
        ) : "") +
        (checksHtml ? (
          '<div class="lesson-sec"><h4>四、通关自检问答（能答出即真懂）</h4><ul style="padding-left:18px">' + checksHtml + "</ul></div>"
        ) : "") +
        '<div class="lesson-sec" style="border-color:var(--accent-purple)">' +
          "<h4>五、边学边记（直接写入 SQLite 数据库）</h4>" +
          '<textarea id="readerNoteInput" class="input-textarea" placeholder="把你读完本节讲义与右侧源码的核心推导或疑问记在这里...">' + esc(item.study_notes || "") + "</textarea>" +
          '<div style="display:flex;gap:10px;justify-content:flex-end;margin-top:8px">' +
            '<button type="button" class="btn btn-sm" id="btnReaderSaveNote">保存学习笔记</button>' +
            '<button type="button" class="btn btn-sm btn-success" id="btnReaderMarkDone">保存笔记并标记本节【已通关】✓</button>' +
          "</div>" +
        "</div>" +
      "</div>" +
      '<div class="reader-right">' +
        '<div class="reader-code-tabs">' + tabsHtml + "</div>" +
        '<div class="reader-code-view" id="readerCodeLines"></div>' +
      "</div>";

    document.getElementById("readerBackdrop").classList.remove("hidden");

    if (preferFile) {
      const prefSlice = await api("/api/source?file=" + encodeURIComponent(preferFile) + "&start=1&end=9999");
      renderCodeSlice(prefSlice);
    } else if (data.initial_code) {
      renderCodeSlice(data.initial_code);
    }

    document.querySelectorAll("#readerBody .js-code-tab").forEach(function (tb) {
      tb.addEventListener("click", async function () {
        document.querySelectorAll("#readerBody .js-code-tab").forEach(function (c) { c.classList.remove("active"); });
        tb.classList.add("active");
        const slice = await api(
          "/api/source?file=" + encodeURIComponent(tb.dataset.file) +
          "&start=" + tb.dataset.start + "&end=" + tb.dataset.end
        );
        renderCodeSlice(slice);
      });
    });

    document.getElementById("btnReaderSaveNote").onclick = async function () {
      const notes = document.getElementById("readerNoteInput").value;
      await api("/api/roadmap/" + item.id, {
        method: "PUT",
        body: JSON.stringify({ study_notes: notes, status: item.status === "todo" ? "in_progress" : item.status }),
      });
      toast("学习笔记已保存至数据库！");
      reloadActiveTab();
    };

    document.getElementById("btnReaderMarkDone").onclick = async function () {
      const notes = document.getElementById("readerNoteInput").value;
      await api("/api/roadmap/" + item.id, {
        method: "PUT",
        body: JSON.stringify({ study_notes: notes, status: "done", mastery_level: Math.max(4, item.mastery_level || 0) }),
      });
      toast("恭喜通关本节！进度与笔记已同步更新。");
      closeReader();
      reloadActiveTab();
    };
  }

  function initEvents() {
    document.querySelectorAll(".nav-btn").forEach(function (btn) {
      btn.addEventListener("click", function () { switchTab(btn.dataset.tab); });
    });
    document.querySelectorAll("[data-goto]").forEach(function (btn) {
      btn.addEventListener("click", function () { switchTab(btn.dataset.goto); });
    });
    document.querySelectorAll("#globalTrackBar .chip").forEach(function (chip) {
      chip.addEventListener("click", function () { setGlobalTrack(chip.dataset.track); });
    });

    document.getElementById("btnExportVault").addEventListener("click", exportVault);
    document.getElementById("btnDownloadSnap").addEventListener("click", downloadSnapshotFile);
    document.getElementById("btnRestoreSnap").addEventListener("click", restoreFromVaultSnapshot);
    document.getElementById("modalCloseBtn").addEventListener("click", closeModal);
    document.getElementById("readerCloseBtn").addEventListener("click", closeReader);

    // Roadmap
    document.querySelectorAll("#roadmapStageFilters .chip").forEach(function (chip) {
      chip.addEventListener("click", function () {
        document.querySelectorAll("#roadmapStageFilters .chip").forEach(function (c) { c.classList.remove("active"); });
        chip.classList.add("active");
        state.roadmapStage = chip.dataset.stage;
        loadRoadmap();
      });
    });
    document.getElementById("roadmapPillarFilter").addEventListener("change", function (e) {
      state.roadmapPillar = e.target.value;
      loadRoadmap();
    });
    document.getElementById("btnNewRoadmap").addEventListener("click", function () { openRoadmapModal(null); });

    // Reports
    document.getElementById("viewModeCards").addEventListener("click", function () {
      state.reportViewMode = "cards";
      document.getElementById("viewModeCards").classList.add("active");
      document.getElementById("viewModeMatrix").classList.remove("active");
      renderReports();
    });
    document.getElementById("viewModeMatrix").addEventListener("click", function () {
      state.reportViewMode = "matrix";
      document.getElementById("viewModeMatrix").classList.add("active");
      document.getElementById("viewModeCards").classList.remove("active");
      renderReports();
    });
    document.getElementById("reportSearchInput").addEventListener("input", loadReports);
    document.getElementById("reportTierFilter").addEventListener("change", loadReports);
    document.getElementById("btnNewReport").addEventListener("click", function () { openReportModal(null); });

    // Signals
    document.querySelectorAll("#signalStatusFilters .chip").forEach(function (chip) {
      chip.addEventListener("click", function () {
        document.querySelectorAll("#signalStatusFilters .chip").forEach(function (c) { c.classList.remove("active"); });
        chip.classList.add("active");
        state.signalStatus = chip.dataset.status;
        loadSignals();
      });
    });
    document.getElementById("btnNewSignal").addEventListener("click", openSignalModal);

    // Dual-Mode Calculator
    document.getElementById("calcModePost").addEventListener("click", function () { setCalcMode("post"); });
    document.getElementById("calcModePre").addEventListener("click", function () { setCalcMode("pre"); });

    ["postAlgo", "postTuningMode", "postModelB", "postHwPreset", "postPrompts", "postGroupG", "postMaxSeq"].forEach(function (id) {
      document.getElementById(id).addEventListener("input", runPostCalculator);
      document.getElementById(id).addEventListener("change", runPostCalculator);
    });

    [
      "calcTotalParams", "calcActiveParams", "calcTokensB", "calcPrecision",
      "calcOptimizer", "calcZero", "calcNumGpus", "calcGpuPeak", "calcMfu", "calcSeqPreset",
    ].forEach(function (id) {
      document.getElementById(id).addEventListener("input", runPreCalculator);
      document.getElementById(id).addEventListener("change", runPreCalculator);
    });

    document.querySelectorAll(".js-pre-preset").forEach(function (btn) {
      btn.addEventListener("click", function () {
        document.getElementById("calcNumGpus").value = btn.dataset.gpus;
        document.getElementById("calcGpuPeak").value = btn.dataset.peak;
        document.getElementById("calcZero").value = btn.dataset.zero;
        document.getElementById("calcTotalParams").value = btn.dataset.params;
        document.getElementById("calcActiveParams").value = btn.dataset.params;
        document.getElementById("calcTokensB").value = btn.dataset.tok;
        runPreCalculator();
      });
    });

    document.getElementById("btnSaveCalcToExp").addEventListener("click", function () {
      if (state.calcMode === "post" && state.lastPostCalc) {
        const inp = state.lastPostCalc.input;
        const out = state.lastPostCalc.output;
        openExperimentModal({
          track: "posttrain",
          title: inp.model_params_b + "B 基座 " + inp.algo + " (" + inp.tuning_mode + ") 单卡后训练实验",
          stage: inp.algo === "GRPO" ? 3 : 2,
          hypothesis: "总耗时预估 " + out.total_hours + "h (采样占比 " + out.rollout_share_pct + "%)，峰值显存 " + out.vram_per_gpu_gb + " GB。诊断：" + out.diagnosis,
          model_params_m: inp.model_params_b * 1000,
          active_params_m: inp.model_params_b * 1000,
          tokens_b: Number((out.total_tokens_m / 1000.0).toFixed(3)),
          architecture_spec: inp.model_params_b + "B Base (" + inp.tuning_mode + ")",
          optimizer_spec: inp.algo + (inp.algo === "GRPO" ? (" G=" + inp.group_size) : ""),
          precision_spec: "BF16",
          parallel_spec: "Single 96GB Card",
          hardware_spec: out.hw_name,
          est_flops: "Rollout " + out.rollout_hours + "h + Update " + out.update_hours + "h",
          est_vram_gb: out.vram_per_gpu_gb,
          val_loss: null,
          achieved_mfu: null,
          status: "planned",
          pitfall_postmortem: "",
          conclusion: "",
        });
      } else if (state.lastPreCalc) {
        const inp = state.lastPreCalc.input;
        const out = state.lastPreCalc.output;
        openExperimentModal({
          track: "pretrain",
          title: inp.total_params_m + "M 预训练消融实验 (" + inp.tokens_b + "B Tokens)",
          stage: 2,
          hypothesis: "算力预算 " + out.total_flops_sci + "，预计耗时 " + out.wall_hours + "h。",
          model_params_m: inp.total_params_m,
          active_params_m: inp.active_params_m,
          tokens_b: inp.tokens_b,
          architecture_spec: "Modern Pre-Norm Transformer",
          optimizer_spec: inp.optimizer,
          precision_spec: inp.precision,
          parallel_spec: "ZeRO-" + inp.zero_stage,
          hardware_spec: inp.num_gpus + "x GPU (" + inp.gpu_peak_tflops + " TF)",
          est_flops: out.total_flops_sci,
          est_vram_gb: out.vram_per_gpu_gb,
          val_loss: null,
          achieved_mfu: null,
          status: "planned",
          pitfall_postmortem: "",
          conclusion: "",
        });
      }
    });

    document.getElementById("btnNewExperiment").addEventListener("click", function () { openExperimentModal(null); });

    // Evaluations leaderboard events
    document.querySelectorAll("#evalStageFilters .chip").forEach(function (chip) {
      chip.addEventListener("click", function () {
        document.querySelectorAll("#evalStageFilters .chip").forEach(function (c) { c.classList.remove("active"); });
        chip.classList.add("active");
        state.evalStageFilter = chip.dataset.stage;
        loadEvaluations();
      });
    });
    document.getElementById("btnNewEval").addEventListener("click", function () { openEvalModal(null); });
    document.getElementById("btnOpenEvalLesson").addEventListener("click", async function () {
      const rm = await api("/api/roadmap?track=eval_infer");
      const targetId = (rm.items && rm.items.length) ? rm.items[0].id : 1;
      openStudyReader(targetId);
    });
  }

  document.addEventListener("DOMContentLoaded", function () {
    initEvents();
    refreshDashboard();
  });
})();
