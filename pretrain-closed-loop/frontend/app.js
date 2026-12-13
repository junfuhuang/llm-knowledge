/* LLM Pre-training Closed-Loop Workbench Frontend */
(function () {
  "use strict";

  const state = {
    activeTab: "dashboard",
    dashboard: null,
    roadmap: [],
    roadmapStage: "",
    roadmapPillar: "",
    reports: [],
    reportViewMode: "cards", // cards | matrix
    selectedMatrixIds: new Set(),
    signals: [],
    signalStatus: "",
    signalTopic: "",
    experiments: [],
    lastCalc: null,
  };

  const TAB_META = {
    dashboard: {
      title: "闭环总览仪表盘",
      sub: "打底课程 · 开源技术报告 · 闭源反向信号 · 小规模消融实验 · Git 归档全链路",
    },
    roadmap: {
      title: "四阶段预训练系统打底路线图",
      sub: "CS336 + FineWeb + Smol Training Playbook + Ultra-Scale Playbook 结构化通关清单",
    },
    reports: {
      title: "前沿技术报告 6 维精读与对比矩阵",
      sub: "按『架构 / 数据 / 优化与低精度 / 分布式系统 / Mid-training / 复现启发』统一拆解",
    },
    signals: {
      title: "高信噪比前沿追踪管道 (Signal Inbox)",
      sub: "捕获 arXiv / MLSys / 开源博客 / 闭源 System Card 信号，一键晋升精读或转化为实验",
    },
    lab: {
      title: "小规模炼丹实验室 & 算力显存推演器",
      sub: "6ND 算力与 ZeRO 显存推演 + 真实收敛指标与 Loss Spike 踩坑复盘",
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

  async function api(path, options) {
    const opts = Object.assign({ headers: { "Content-Type": "application/json" } }, options || {});
    const res = await fetch(path, opts);
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.error || ("HTTP " + res.status));
    }
    return data;
  }

  function toast(msg) {
    const box = document.getElementById("toastContainer");
    const el = document.createElement("div");
    el.className = "toast";
    el.textContent = msg;
    box.appendChild(el);
    setTimeout(function () {
      el.remove();
    }, 3600);
  }

  /* ---------------- Navigation ---------------- */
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

    if (tab === "dashboard") refreshDashboard();
    if (tab === "roadmap") loadRoadmap();
    if (tab === "reports") loadReports();
    if (tab === "signals") loadSignals();
    if (tab === "lab") {
      runCalculator();
      loadExperiments();
    }
  }

  /* ---------------- Dashboard ---------------- */
  async function refreshDashboard() {
    const d = await api("/api/dashboard");
    state.dashboard = d;

    document.getElementById("badgeRoadmap").textContent = d.roadmap.progress_pct + "%";
    document.getElementById("badgeReports").textContent = d.reports.total;
    document.getElementById("badgeSignals").textContent = d.signals.inbox;
    document.getElementById("badgeLab").textContent = d.experiments.total;

    const flowSteps = [
      {
        step: "Step 1 · 输入捕获",
        title: "高信噪比追踪池",
        metric: d.signals.inbox + " 待分拣 / " + d.signals.total + " 总计",
        desc: "arXiv · MLSys · 博客 · 闭源 System Card",
        tab: "signals",
      },
      {
        step: "Step 2 · 体系打底",
        title: "四阶段核心课程",
        metric: d.roadmap.done + " / " + d.roadmap.total + " (" + d.roadmap.progress_pct + "%)",
        desc: "CS336 · Smol & Ultra-Scale Playbook",
        tab: "roadmap",
      },
      {
        step: "Step 3 · 深度拆解",
        title: "6 维技术报告矩阵",
        metric: d.reports.completed + " 篇完结 / " + d.reports.drafts + " 在读",
        desc: "DeepSeek · OLMo · Qwen · 闭源反向信号",
        tab: "reports",
      },
      {
        step: "Step 4 · 动手验证",
        title: "小规模消融实验室",
        metric: d.experiments.total + " 组 (" + d.experiments.pitfalls + " 踩坑复盘)",
        desc: "6ND 算力推演 · Loss Spike 与 MFU 实测",
        tab: "lab",
      },
      {
        step: "Step 5 · 归档回流",
        title: "Git Markdown 知识库",
        metric: "一键同步导出",
        desc: "生成 knowledge-vault/*.md 推送远端",
        action: "export",
      },
    ];

    const flowEl = document.getElementById("loopFlowGrid");
    flowEl.innerHTML = flowSteps
      .map(function (s, idx) {
        return (
          '<div class="flow-step" data-idx="' + idx + '">' +
          '<div class="flow-step-num">' + esc(s.step) + "</div>" +
          '<div class="flow-step-title">' + esc(s.title) + "</div>" +
          '<div class="flow-step-metric">' + esc(s.metric) + "</div>" +
          '<div class="flow-step-desc">' + esc(s.desc) + "</div>" +
          "</div>"
        );
      })
      .join("");

    flowEl.querySelectorAll(".flow-step").forEach(function (card) {
      card.addEventListener("click", function () {
        const item = flowSteps[Number(card.dataset.idx)];
        if (item.action === "export") {
          exportVault();
        } else if (item.tab) {
          switchTab(item.tab);
        }
      });
    });

    // Stages progress
    const stageEl = document.getElementById("stageProgressList");
    stageEl.innerHTML = [1, 2, 3, 4]
      .map(function (num) {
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
      })
      .join("");

    // Pillars mastery
    const pillarEl = document.getElementById("pillarStatsList");
    pillarEl.innerHTML = d.roadmap.pillars
      .map(function (p) {
        const pct = Math.min(100, Math.round((p.avg_mastery / 5.0) * 100));
        return (
          "<div>" +
          '<div class="progress-row-head">' +
          "<span><strong>" + esc(p.pillar) + "</strong> <span class='muted-text'>(完成 " + p.done + "/" + p.total + ")</span></span>" +
          '<span class="tag tag-purple">平均掌握度 ' + p.avg_mastery + " / 5</span>" +
          "</div>" +
          '<div class="progress-track"><div class="progress-fill" style="width:' + pct + '%"></div></div>' +
          "</div>"
        );
      })
      .join("");

    // Recent events
    const evEl = document.getElementById("recentEventsList");
    evEl.innerHTML = d.recent_events
      .map(function (ev) {
        return (
          '<div class="event-item">' +
          '<span class="tag tag-blue">' + esc(ev.event_type) + "</span>" +
          '<span style="flex:1">' + esc(ev.summary) + "</span>" +
          '<span class="event-time">' + esc(ev.created_at) + "</span>" +
          "</div>"
        );
      })
      .join("");
  }

  /* ---------------- 1. 4-Stage Roadmap ---------------- */
  async function loadRoadmap() {
    const params = [];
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

    const grouped = {};
    state.roadmap.forEach(function (item) {
      if (!grouped[item.stage]) grouped[item.stage] = { name: item.stage_name, items: [] };
      grouped[item.stage].items.push(item);
    });

    const pillarColor = {
      Architecture: "tag-blue",
      Data: "tag-green",
      Optimization: "tag-amber",
      Infra: "tag-purple",
      "Mid-training": "tag-red",
    };

    const statusLabel = {
      todo: { text: "待开始", cls: "tag-amber" },
      in_progress: { text: "学习中", cls: "tag-blue" },
      done: { text: "已通关", cls: "tag-green" },
    };

    container.innerHTML = Object.keys(grouped)
      .sort()
      .map(function (stageKey) {
        const grp = grouped[stageKey];
        const cards = grp.items
          .map(function (item) {
            const st = statusLabel[item.status] || statusLabel.todo;
            const pCls = pillarColor[item.pillar] || "tag-blue";
            const stars = "★".repeat(item.mastery_level) + "☆".repeat(5 - item.mastery_level);
            const resLink = item.resource_url
              ? '<a href="' + esc(item.resource_url) + '" target="_blank" style="color:#7eb0ff">' + esc(item.resource_name) + " ↗</a>"
              : esc(item.resource_name);

            return (
              '<div class="roadmap-item-card ' + (item.status === "done" ? "done" : "") + '">' +
              '<div class="roadmap-main">' +
              '<div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap">' +
              '<span class="tag ' + pCls + '">' + esc(item.pillar) + "</span>" +
              '<span class="tag ' + st.cls + '">' + st.text + "</span>" +
              '<span class="muted-text" title="掌握度">' + stars + " (" + item.mastery_level + "/5)</span>" +
              "</div>" +
              '<div class="roadmap-title">' + esc(item.title) + "</div>" +
              '<div class="roadmap-meta"><strong>核心教材/源码：</strong>' + resLink + "</div>" +
              '<div class="roadmap-meta"><strong>闭环产出标准：</strong>' + esc(item.deliverable) + "</div>" +
              (item.study_notes ? '<div class="roadmap-notes"><strong>学习笔记：</strong>' + esc(item.study_notes) + "</div>" : "") +
              "</div>" +
              '<div class="roadmap-controls">' +
              '<select class="input-select btn-sm js-rm-status" data-id="' + item.id + '">' +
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
          })
          .join("");
        return (
          '<div class="roadmap-stage-block">' +
          '<div class="roadmap-stage-header">' + esc(grp.name) + "</div>" +
          cards +
          "</div>"
        );
      })
      .join("");

    container.querySelectorAll(".js-rm-status").forEach(function (sel) {
      sel.addEventListener("change", async function () {
        const id = Number(sel.dataset.id);
        await api("/api/roadmap/" + id, {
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
      stage: 1,
      pillar: "Architecture",
      title: "",
      resource_name: "",
      resource_url: "",
      deliverable: "",
      status: "todo",
      mastery_level: 0,
      study_notes: "",
    };

    openModal(
      isEdit ? "编辑学习节点与复盘笔记" : "新增四阶段预训练学习节点",
      '<div class="form-row-3">' +
        '<label>所属阶段<select name="stage" class="input-select">' +
          [1, 2, 3, 4].map(function (s) {
            return '<option value="' + s + '"' + (Number(d.stage) === s ? " selected" : "") + ">阶段 " + s + "</option>";
          }).join("") +
        "</select></label>" +
        '<label>核心支柱<select name="pillar" class="input-select">' +
          ["Architecture", "Data", "Optimization", "Infra", "Mid-training"].map(function (p) {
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
    if (tier) params.push("openness_tier=" + encodeURIComponent(tier));
    if (q) params.push("q=" + encodeURIComponent(q));
    const qs = params.length ? "?" + params.join("&") : "";
    const res = await api("/api/reports" + qs);
    state.reports = res.items;

    if (state.selectedMatrixIds.size === 0 && state.reports.length) {
      state.reports.slice(0, 4).forEach(function (r) {
        state.selectedMatrixIds.add(r.id);
      });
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

      cardsEl.innerHTML = state.reports
        .map(function (rep) {
          const tb = tierBadges[rep.openness_tier] || tierBadges["Open-Weights-Report"];
          const stBadge = rep.reading_status === "completed"
            ? '<span class="tag tag-green">已精读</span>'
            : '<span class="tag tag-purple">精读拆解中</span>';

          return (
            '<div class="report-card">' +
            '<div class="report-card-top">' +
            "<div>" +
            '<div style="display:flex;gap:8px;align-items:center;margin-bottom:6px;flex-wrap:wrap">' +
            '<span class="tag tag-purple">' + esc(rep.model_family) + "</span>" +
            '<span class="tag ' + tb.cls + '">' + tb.text + "</span>" +
            stBadge +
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
            '<div class="dim-box"><div class="dim-box-title">01 · 架构创新 (Attention / MoE / 拓扑)</div><div class="dim-box-body">' + esc(rep.dim_architecture) + "</div></div>" +
            '<div class="dim-box"><div class="dim-box-title">02 · 数据工程与合成配比 (Data Pipeline)</div><div class="dim-box-body">' + esc(rep.dim_data_pipeline) + "</div></div>" +
            '<div class="dim-box"><div class="dim-box-title">03 · 优化器、低精度与训练稳定性</div><div class="dim-box-body">' + esc(rep.dim_optimization_precision) + "</div></div>" +
            '<div class="dim-box"><div class="dim-box-title">04 · 分布式系统、KV 压缩与 MFU</div><div class="dim-box-body">' + esc(rep.dim_distributed_infra) + "</div></div>" +
            '<div class="dim-box"><div class="dim-box-title">05 · Mid-training、长上下文与 RL 衔接</div><div class="dim-box-body">' + esc(rep.dim_mid_training) + "</div></div>" +
            '<div class="dim-box"><div class="dim-box-title">06 · 核心结论与小规模复现启发</div><div class="dim-box-body">' + esc(rep.dim_takeaways) + "</div></div>" +
            "</div>" +
            "</div>"
          );
        })
        .join("");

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
      // Matrix comparison mode
      cardsEl.classList.add("hidden");
      matrixEl.classList.remove("hidden");

      const selectorHtml =
        '<div class="matrix-selector"><span class="muted-text" style="align-self:center">勾选参与横向对比的模型家族：</span>' +
        state.reports
          .map(function (r) {
            const checked = state.selectedMatrixIds.has(r.id) ? "checked" : "";
            return (
              '<label style="display:inline-flex;align-items:center;gap:5px;cursor:pointer;font-size:13px">' +
              '<input type="checkbox" class="js-matrix-chk" data-id="' + r.id + '" ' + checked + " /> " +
              esc(r.model_family) +
              "</label>"
            );
          })
          .join("") +
        "</div>";

      const chosen = state.reports.filter(function (r) { return state.selectedMatrixIds.has(r.id); });
      if (!chosen.length) {
        matrixEl.innerHTML = selectorHtml + '<div class="muted-text">请至少勾选 1 个模型家族进行横向对比。</div>';
      } else {
        const dims = [
          { key: "dim_architecture", label: "01 · 架构创新" },
          { key: "dim_data_pipeline", label: "02 · 数据工程与配比" },
          { key: "dim_optimization_precision", label: "03 · 优化与低精度稳定性" },
          { key: "dim_distributed_infra", label: "04 · 分布式系统与 MFU" },
          { key: "dim_mid_training", label: "05 · Mid-training & RL 衔接" },
          { key: "dim_takeaways", label: "06 · 核心复现启发" },
        ];

        const headCols = chosen
          .map(function (r) {
            return "<th>" + esc(r.model_family) + "<div class='muted-text'>" + esc(r.organization) + " (" + esc(r.release_period) + ")</div></th>";
          })
          .join("");

        const bodyRows = dims
          .map(function (dim) {
            const tds = chosen
              .map(function (r) {
                return '<td style="white-space:pre-line">' + esc(r[dim.key]) + "</td>";
              })
              .join("");
            return "<tr><td class='matrix-dim-col'>" + esc(dim.label) + "</td>" + tds + "</tr>";
          })
          .join("");

        matrixEl.innerHTML =
          selectorHtml +
          '<table class="matrix-table"><thead><tr><th class="matrix-dim-col">拆解维度</th>' +
          headCols +
          "</tr></thead><tbody>" +
          bodyRows +
          "</tbody></table>";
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
      model_family: "",
      report_title: "",
      organization: "",
      release_period: "2026",
      openness_tier: "Open-Weights-Report",
      source_url: "",
      reading_status: "completed",
      rating: 5,
      dim_architecture: "",
      dim_data_pipeline: "",
      dim_optimization_precision: "",
      dim_distributed_infra: "",
      dim_mid_training: "",
      dim_takeaways: "",
    };

    openModal(
      isEdit ? "编辑 6 维技术报告拆解卡片" : "新建 6 维技术报告 / System Card 拆解",
      '<div class="grid-2col">' +
        '<label>模型家族名称 *<input type="text" name="model_family" class="input-text" required placeholder="如 DeepSeek-V4 / OLMo 3" value="' + esc(d.model_family) + '" /></label>' +
        '<label>研发机构<input type="text" name="organization" class="input-text" value="' + esc(d.organization) + '" /></label>' +
      "</div>" +
      '<label>技术报告 / 系统卡标题 *<input type="text" name="report_title" class="input-text" required value="' + esc(d.report_title) + '" /></label>' +
      '<div class="form-row-3">' +
        '<label>开放层级<select name="openness_tier" class="input-select">' +
          '<option value="Fully-Open"' + (d.openness_tier === "Fully-Open" ? " selected" : "") + ">100% 全透明开源</option>" +
          '<option value="Open-Weights-Report"' + (d.openness_tier === "Open-Weights-Report" ? " selected" : "") + ">开放权重技术报告</option>" +
          '<option value="Closed-System-Card"' + (d.openness_tier === "Closed-System-Card" ? " selected" : "") + ">闭源 System/Model Card</option>" +
        "</select></label>" +
        '<label>发布时间<input type="text" name="release_period" class="input-text" value="' + esc(d.release_period) + '" /></label>' +
        '<label>精读状态<select name="reading_status" class="input-select">' +
          '<option value="in_progress"' + (d.reading_status === "in_progress" ? " selected" : "") + ">精读拆解中</option>" +
          '<option value="completed"' + (d.reading_status === "completed" ? " selected" : "") + ">已完成精读</option>" +
        "</select></label>" +
      "</div>" +
      '<label>原文链接 (arXiv / GitHub / System Card URL)<input type="text" name="source_url" class="input-text" value="' + esc(d.source_url) + '" /></label>' +
      '<label>01 · 架构创新 (Attention / MoE / 位置编码)<textarea name="dim_architecture" class="input-textarea">' + esc(d.dim_architecture) + "</textarea></label>" +
      '<label>02 · 数据工程与合成语料配比<textarea name="dim_data_pipeline" class="input-textarea">' + esc(d.dim_data_pipeline) + "</textarea></label>" +
      '<label>03 · 优化器、学习率调度、低精度 (FP8) 与稳定性<textarea name="dim_optimization_precision" class="input-textarea">' + esc(d.dim_optimization_precision) + "</textarea></label>" +
      '<label>04 · 分布式并行拓扑、KV 压缩与 MFU<textarea name="dim_distributed_infra" class="input-textarea">' + esc(d.dim_distributed_infra) + "</textarea></label>" +
      '<label>05 · Mid-training、长上下文扩展与 RL 衔接<textarea name="dim_mid_training" class="input-textarea">' + esc(d.dim_mid_training) + "</textarea></label>" +
      '<label>06 · 核心评测结论与小规模可复现启发<textarea name="dim_takeaways" class="input-textarea">' + esc(d.dim_takeaways) + "</textarea></label>",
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
    if (state.signalStatus) params.push("triage_status=" + encodeURIComponent(state.signalStatus));
    if (state.signalTopic) params.push("topic_tag=" + encodeURIComponent(state.signalTopic));
    const qs = params.length ? "?" + params.join("&") : "";
    const res = await api("/api/signals" + qs);
    state.signals = res.items;
    renderSignals();
  }

  function renderSignals() {
    const container = document.getElementById("signalsContainer");
    if (!state.signals.length) {
      container.innerHTML = '<div class="card muted-text">当前筛选条件下暂无前沿追踪信号。</div>';
      return;
    }

    const statusBadge = {
      inbox: { text: "待分拣", cls: "tag-amber" },
      reading: { text: "研读中", cls: "tag-blue" },
      promoted: { text: "已闭环转化", cls: "tag-green" },
      archived: { text: "已归档", cls: "tag-purple" },
    };

    container.innerHTML = state.signals
      .map(function (sig) {
        const sb = statusBadge[sig.triage_status] || statusBadge.inbox;
        const linkHtml = sig.url
          ? '<a href="' + esc(sig.url) + '" target="_blank" style="color:#7eb0ff">' + esc(sig.source_type) + " ↗</a>"
          : esc(sig.source_type);

        return (
          '<div class="signal-card">' +
          '<div style="flex:1">' +
          '<div style="display:flex;gap:8px;align-items:center;margin-bottom:6px;flex-wrap:wrap">' +
          '<span class="tag ' + sb.cls + '">' + sb.text + "</span>" +
          '<span class="tag tag-purple">' + esc(sig.topic_tag) + "</span>" +
          '<span class="tag tag-blue">信噪评分 ' + sig.signal_score + "/5</span>" +
          '<span class="muted-text">' + linkHtml + " · " + esc(sig.source_org) + " · " + esc(sig.published_date) + "</span>" +
          "</div>" +
          '<h4 style="font-size:15px;color:#fff;margin-bottom:6px">' + esc(sig.title) + "</h4>" +
          '<p style="font-size:13px;color:var(--text-sub)"><strong>核心信号提炼：</strong>' + esc(sig.core_signal) + "</p>" +
          "</div>" +
          '<div class="signal-actions">' +
          '<button class="btn btn-sm btn-success js-sig-to-rep" data-id="' + sig.id + '">晋升为 6 维精读卡片 →</button>' +
          '<button class="btn btn-sm btn-amber js-sig-to-exp" data-id="' + sig.id + '">转化为消融实验计划 →</button>' +
          '<div style="display:flex;gap:6px">' +
          '<button class="btn btn-sm js-sig-reading" data-id="' + sig.id + '" style="flex:1">标为在读</button>' +
          '<button class="btn btn-sm btn-danger js-sig-del" data-id="' + sig.id + '">删除</button>' +
          "</div>" +
          "</div>" +
          "</div>"
        );
      })
      .join("");

    container.querySelectorAll(".js-sig-to-rep").forEach(function (btn) {
      btn.addEventListener("click", async function () {
        const res = await api("/api/signals/" + Number(btn.dataset.id) + "/promote-report", { method: "POST" });
        toast("已晋升为 6 维精读草稿，正在打开编辑器完善 6 个维度！");
        await refreshDashboard();
        switchTab("reports");
        await loadReports();
        openReportModal(res.report);
      });
    });

    container.querySelectorAll(".js-sig-to-exp").forEach(function (btn) {
      btn.addEventListener("click", async function () {
        const res = await api("/api/signals/" + Number(btn.dataset.id) + "/promote-experiment", { method: "POST" });
        toast("已生成消融实验计划 " + res.experiment.exp_code + "！");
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
    openModal(
      "录入高信噪比前沿追踪信号",
      '<label>论文 / 博客 / System Card 标题 *<input type="text" name="title" class="input-text" required placeholder="例如：Scaling Laws for FP4 Pretraining..." /></label>' +
      '<div class="form-row-3">' +
        '<label>来源渠道<select name="source_type" class="input-select">' +
          '<option value="arXiv">arXiv (cs.CL/LG/DC)</option>' +
          '<option value="Open-Tech-Report">开源模型技术报告</option>' +
          '<option value="System-Card">闭源大厂 System/Model Card</option>' +
          '<option value="MLSys/Conf">MLSys / NeurIPS / ICML / ICLR</option>' +
          '<option value="Tech-Blog">一线工程团队深度博客</option>' +
        "</select></label>" +
        '<label>追踪主题标签<select name="topic_tag" class="input-select">' +
          '<option value="MoE">MoE</option>' +
          '<option value="Hybrid-Attention">Hybrid-Attention</option>' +
          '<option value="Optimizer/FP8">Optimizer/FP8</option>' +
          '<option value="Data/Mid-training">Data/Mid-training</option>' +
          '<option value="Scaling/Infra">Scaling/Infra</option>' +
          '<option value="Agentic-Pretrain">Agentic-Pretrain</option>' +
        "</select></label>" +
        '<label>信噪价值分 (1-5)<input type="number" name="signal_score" class="input-text" min="1" max="5" value="5" /></label>' +
      "</div>" +
      '<div class="grid-2col">' +
        '<label>发布机构 / 作者团队<input type="text" name="source_org" class="input-text" placeholder="如 DeepSeek / AI2 / Anthropic" /></label>' +
        '<label>链接 URL (可选)<input type="text" name="url" class="input-text" /></label>' +
      "</div>" +
      '<label>一句话核心预训练信号提炼 *<textarea name="core_signal" class="input-textarea" required placeholder="这篇文章解决了什么真实瓶颈？或从闭源 System Card 反推出了什么训练趋势？"></textarea></label>',
      async function (formData) {
        await api("/api/signals", { method: "POST", body: JSON.stringify(formData) });
        toast("新前沿信号已进入追踪池");
        loadSignals();
        refreshDashboard();
      }
    );
  }

  /* ---------------- 4. Compute/VRAM Calculator & Ablation Lab ---------------- */
  async function runCalculator() {
    const seqPreset = document.getElementById("calcSeqPreset").value.split("x");
    const payload = {
      total_params_m: Number(document.getElementById("calcTotalParams").value) || 350,
      active_params_m: Number(document.getElementById("calcActiveParams").value) || 350,
      tokens_b: Number(document.getElementById("calcTokensB").value) || 7.0,
      precision: document.getElementById("calcPrecision").value,
      optimizer: document.getElementById("calcOptimizer").value,
      zero_stage: Number(document.getElementById("calcZero").value),
      num_gpus: Number(document.getElementById("calcNumGpus").value) || 8,
      gpu_peak_tflops: Number(document.getElementById("calcGpuPeak").value) || 312,
      mfu_pct: Number(document.getElementById("calcMfu").value) || 48,
      micro_batch: Number(seqPreset[0]),
      seq_len: Number(seqPreset[1]),
      activation_checkpointing: true,
    };

    const res = await api("/api/calculator/estimate", {
      method: "POST",
      body: JSON.stringify(payload),
    });
    state.lastCalc = { input: payload, output: res };

    const b = res.vram_breakdown_gb;
    const totalVram = Math.max(0.1, res.vram_per_gpu_gb);
    const pct = function (v) { return Math.max(2, Math.round((v / totalVram) * 100)); };

    document.getElementById("calcResultBox").innerHTML =
      '<div class="calc-kpi-grid">' +
        '<div class="calc-kpi"><div class="calc-kpi-label">总训练算力 (6·N_act·D)</div><div class="calc-kpi-val">' + esc(res.total_flops_sci) + "</div></div>" +
        '<div class="calc-kpi"><div class="calc-kpi-label">预估训练耗时</div><div class="calc-kpi-val">' + res.wall_hours + " h (" + res.wall_days + " 天)</div></div>" +
        '<div class="calc-kpi"><div class="calc-kpi-label">预估单卡显存峰值</div><div class="calc-kpi-val" style="color:var(--accent-green)">' + res.vram_per_gpu_gb + " GB</div></div>" +
      "</div>" +
      "<div>" +
        '<div style="display:flex;justify-content:space-between;font-size:12px"><span>单卡显存分布账本 (开启 Activation Checkpointing)</span><span>总计 ' + res.gpu_hours + " GPU·Hours</span></div>" +
        '<div class="vram-bar">' +
          '<div style="width:' + pct(b.weights) + '%;background:#4f8cff" title="参数权重"></div>' +
          '<div style="width:' + pct(b.gradients) + '%;background:#a78bfa" title="梯度"></div>' +
          '<div style="width:' + pct(b.optimizer_states) + '%;background:#f5b041" title="优化器状态"></div>' +
          '<div style="width:' + pct(b.activations) + '%;background:#2dd4a7" title="激活值"></div>' +
          '<div style="width:' + pct(b.runtime_overhead) + '%;background:#64748b" title="运行时开销"></div>' +
        "</div>" +
        '<div class="vram-legend">' +
          "<span><b style='color:#4f8cff'>■</b> 权重 " + b.weights + "G</span>" +
          "<span><b style='color:#a78bfa'>■</b> 梯度 " + b.gradients + "G</span>" +
          "<span><b style='color:#f5b041'>■</b> 优化器 " + b.optimizer_states + "G</span>" +
          "<span><b style='color:#2dd4a7'>■</b> 激活 " + b.activations + "G</span>" +
          "<span><b style='color:#94a3b8'>■</b> 通信/缓存 " + b.runtime_overhead + "G</span>" +
        "</div>" +
      "</div>" +
      '<div style="font-size:12.5px;padding:8px 10px;background:var(--bg-card);border-radius:6px;border-left:3px solid var(--primary)">' +
        "<strong>数据/激活参数比 (" + res.tokens_per_active_param + " Tokens/Param)：</strong>" + esc(res.scaling_regime) +
      "</div>";
  }

  async function loadExperiments() {
    const res = await api("/api/experiments");
    state.experiments = res.items;
    renderExperiments();
  }

  function renderExperiments() {
    const container = document.getElementById("experimentsContainer");
    const statusMap = {
      planned: { text: "计划待跑", cls: "tag-blue" },
      running: { text: "训练进行中", cls: "tag-purple" },
      completed: { text: "已完成验证", cls: "tag-green" },
      pitfall_logged: { text: "踩坑已复盘 (Loss Spike)", cls: "tag-amber" },
    };

    container.innerHTML = state.experiments
      .map(function (exp) {
        const st = statusMap[exp.status] || statusMap.planned;
        const ratio = exp.active_params_m ? ((exp.tokens_b * 1000.0) / exp.active_params_m).toFixed(1) : "-";
        return (
          '<div class="exp-card">' +
          '<div style="display:flex;justify-content:space-between;align-items:flex-start;gap:10px">' +
          "<div>" +
          '<div style="display:flex;gap:8px;align-items:center;margin-bottom:5px;flex-wrap:wrap">' +
          '<span class="tag tag-purple">' + esc(exp.exp_code) + "</span>" +
          '<span class="tag ' + st.cls + '">' + st.text + "</span>" +
          '<span class="muted-text">Stage ' + exp.stage + " · " + esc(exp.precision_spec) + " · " + esc(exp.parallel_spec) + "</span>" +
          "</div>" +
          '<h4 style="font-size:15px;color:#fff">' + esc(exp.title) + "</h4>" +
          "</div>" +
          '<div style="display:flex;gap:6px">' +
          '<button class="btn btn-sm js-exp-edit" data-id="' + exp.id + '">编辑/复盘</button>' +
          '<button class="btn btn-sm btn-danger js-exp-del" data-id="' + exp.id + '">删除</button>' +
          "</div>" +
          "</div>" +
          '<div style="font-size:12.5px;color:var(--text-sub)">' +
          "<strong>配置：</strong>总参 " + exp.model_params_m + "M (激活 " + exp.active_params_m + "M) · " +
          exp.tokens_b + "B Tokens (" + ratio + "x) · " + esc(exp.optimizer_spec) + " · " + esc(exp.hardware_spec) +
          "</div>" +
          '<div style="font-size:12.5px;color:var(--text-sub)">' +
          "<strong>算力与指标：</strong>" + esc(exp.est_flops || "-") + " · 单卡预估 " + (exp.est_vram_gb || "-") + " GB · " +
          "<strong>Val Loss:</strong> " + (exp.val_loss !== null ? exp.val_loss : "待测") + " · " +
          "<strong>实测 MFU:</strong> " + (exp.achieved_mfu !== null ? exp.achieved_mfu + "%" : "待测") +
          "</div>" +
          '<div style="font-size:13px"><strong>实验假设：</strong>' + esc(exp.hypothesis) + "</div>" +
          (exp.pitfall_postmortem ? '<div class="pitfall-box"><strong>踩坑与稳定性复盘：</strong>' + esc(exp.pitfall_postmortem) + "</div>" : "") +
          (exp.conclusion ? '<div class="conclusion-box"><strong>实验结论：</strong>' + esc(exp.conclusion) + "</div>" : "") +
          "</div>"
        );
      })
      .join("");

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
      title: "",
      stage: 2,
      hypothesis: "",
      model_params_m: 124,
      active_params_m: 124,
      tokens_b: 2.5,
      architecture_spec: "RoPE + RMSNorm + SwiGLU",
      optimizer_spec: "AdamW",
      precision_spec: "BF16",
      parallel_spec: "FSDP (ZeRO-2)",
      hardware_spec: "8x GPU",
      est_flops: "",
      est_vram_gb: 0,
      val_loss: "",
      achieved_mfu: "",
      status: "planned",
      pitfall_postmortem: "",
      conclusion: "",
    };

    openModal(
      isEdit ? "更新实验结果与 Loss Spike 复盘 (" + d.exp_code + ")" : "新建小规模预训练 / 消融实验方案",
      '<label>实验名称 *<input type="text" name="title" class="input-text" required value="' + esc(d.title) + '" /></label>' +
      '<div class="form-row-4">' +
        '<label>总参数 (M)<input type="number" step="0.1" name="model_params_m" class="input-text" value="' + esc(d.model_params_m) + '" /></label>' +
        '<label>激活参数 (M)<input type="number" step="0.1" name="active_params_m" class="input-text" value="' + esc(d.active_params_m) + '" /></label>' +
        '<label>训练 Tokens (B)<input type="number" step="0.1" name="tokens_b" class="input-text" value="' + esc(d.tokens_b) + '" /></label>' +
        '<label>状态<select name="status" class="input-select">' +
          '<option value="planned"' + (d.status === "planned" ? " selected" : "") + ">计划待跑</option>" +
          '<option value="running"' + (d.status === "running" ? " selected" : "") + ">训练进行中</option>" +
          '<option value="completed"' + (d.status === "completed" ? " selected" : "") + ">已完成验证</option>" +
          '<option value="pitfall_logged"' + (d.status === "pitfall_logged" ? " selected" : "") + ">踩坑复盘</option>" +
        "</select></label>" +
      "</div>" +
      '<div class="form-row-3">' +
        '<label>架构规格<input type="text" name="architecture_spec" class="input-text" value="' + esc(d.architecture_spec) + '" /></label>' +
        '<label>优化器与超参<input type="text" name="optimizer_spec" class="input-text" value="' + esc(d.optimizer_spec) + '" /></label>' +
        '<label>精度 / 并行策略<input type="text" name="parallel_spec" class="input-text" value="' + esc(d.parallel_spec) + '" /></label>' +
      "</div>" +
      '<div class="form-row-4">' +
        '<label>训练精度<input type="text" name="precision_spec" class="input-text" value="' + esc(d.precision_spec) + '" /></label>' +
        '<label>硬件集群<input type="text" name="hardware_spec" class="input-text" value="' + esc(d.hardware_spec) + '" /></label>' +
        '<label>最终 Val Loss<input type="number" step="0.001" name="val_loss" class="input-text" value="' + esc(d.val_loss !== null ? d.val_loss : "") + '" /></label>' +
        '<label>实测 MFU (%)<input type="number" step="0.1" name="achieved_mfu" class="input-text" value="' + esc(d.achieved_mfu !== null ? d.achieved_mfu : "") + '" /></label>' +
      "</div>" +
      '<input type="hidden" name="est_flops" value="' + esc(d.est_flops) + '" />' +
      '<input type="hidden" name="est_vram_gb" value="' + esc(d.est_vram_gb) + '" />' +
      '<label>实验核心假设 (Hypothesis)<textarea name="hypothesis" class="input-textarea">' + esc(d.hypothesis) + "</textarea></label>" +
      '<label>踩坑与稳定性复盘 (Loss Spike / Grad Norm / 通信瓶颈)<textarea name="pitfall_postmortem" class="input-textarea">' + esc(d.pitfall_postmortem) + "</textarea></label>" +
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

  /* ---------------- 5. Export Vault ---------------- */
  async function exportVault() {
    const res = await api("/api/export", { method: "POST" });
    toast("导出成功！已同步生成 " + res.file_count + " 个 Markdown 文件至 knowledge-vault/");
    refreshDashboard();
  }

  /* ---------------- Modal Engine ---------------- */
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
      fd.forEach(function (val, key) {
        obj[key] = val;
      });
      await onSubmit(obj);
      closeModal();
    };
  }

  function closeModal() {
    document.getElementById("modalBackdrop").classList.add("hidden");
  }

  /* ---------------- Wire Events ---------------- */
  function initEvents() {
    document.querySelectorAll(".nav-btn").forEach(function (btn) {
      btn.addEventListener("click", function () {
        switchTab(btn.dataset.tab);
      });
    });

    document.querySelectorAll("[data-goto]").forEach(function (btn) {
      btn.addEventListener("click", function () {
        switchTab(btn.dataset.goto);
      });
    });

    document.getElementById("btnExportVault").addEventListener("click", exportVault);
    document.getElementById("modalCloseBtn").addEventListener("click", closeModal);

    // Roadmap filters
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
    document.getElementById("btnNewRoadmap").addEventListener("click", function () {
      openRoadmapModal(null);
    });

    // Reports filters & view switcher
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
    document.getElementById("reportSearchInput").addEventListener("input", function () {
      loadReports();
    });
    document.getElementById("reportTierFilter").addEventListener("change", function () {
      loadReports();
    });
    document.getElementById("btnNewReport").addEventListener("click", function () {
      openReportModal(null);
    });

    // Signals filters
    document.querySelectorAll("#signalStatusFilters .chip").forEach(function (chip) {
      chip.addEventListener("click", function () {
        document.querySelectorAll("#signalStatusFilters .chip").forEach(function (c) { c.classList.remove("active"); });
        chip.classList.add("active");
        state.signalStatus = chip.dataset.status;
        loadSignals();
      });
    });
    document.getElementById("signalTopicFilter").addEventListener("change", function (e) {
      state.signalTopic = e.target.value;
      loadSignals();
    });
    document.getElementById("btnNewSignal").addEventListener("click", openSignalModal);

    // Calculator live triggers
    [
      "calcTotalParams", "calcActiveParams", "calcTokensB", "calcPrecision",
      "calcOptimizer", "calcZero", "calcNumGpus", "calcGpuPeak", "calcMfu", "calcSeqPreset",
    ].forEach(function (id) {
      document.getElementById(id).addEventListener("input", runCalculator);
      document.getElementById(id).addEventListener("change", runCalculator);
    });

    document.getElementById("btnSaveCalcToExp").addEventListener("click", function () {
      if (!state.lastCalc) return;
      const inp = state.lastCalc.input;
      const out = state.lastCalc.output;
      const isMoe = inp.active_params_m < inp.total_params_m;
      openExperimentModal({
        title: (isMoe ? (inp.total_params_m + "M-A" + inp.active_params_m + "M MoE") : (inp.total_params_m + "M Dense")) + " 预训练推演实验 (" + inp.tokens_b + "B Tokens)",
        stage: 2,
        hypothesis: "算力预算 " + out.total_flops_sci + " (" + out.tokens_per_active_param + " Tokens/Param)，预计耗时 " + out.wall_hours + " 小时。",
        model_params_m: inp.total_params_m,
        active_params_m: inp.active_params_m,
        tokens_b: inp.tokens_b,
        architecture_spec: isMoe ? "Fine-grained MoE Transformer" : "Dense Pre-Norm Transformer",
        optimizer_spec: inp.optimizer,
        precision_spec: inp.precision,
        parallel_spec: "ZeRO-" + inp.zero_stage,
        hardware_spec: inp.num_gpus + "x GPU (" + inp.gpu_peak_tflops + " TFLOPs)",
        est_flops: out.total_flops_sci,
        est_vram_gb: out.vram_per_gpu_gb,
        val_loss: null,
        achieved_mfu: null,
        status: "planned",
        pitfall_postmortem: "",
        conclusion: "",
      });
    });

    document.getElementById("btnNewExperiment").addEventListener("click", function () {
      openExperimentModal(null);
    });
  }

  document.addEventListener("DOMContentLoaded", function () {
    initEvents();
    refreshDashboard();
  });
})();
