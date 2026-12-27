"use strict";
(() => {
  const $ = id => document.getElementById(id);
  const initial = JSON.parse($("data").textContent);
  const order = ["regressed", "inconclusive", "still_failing", "improved", "unchanged"];
  const selectedRule = new WeakMap();
  let report, selected, rows;
  function el(name, className, text) {
    const node = document.createElement(name);
    if (className) node.className = className;
    if (text != null) node.textContent = text;
    return node;
  }
  function tag(value) {
    if (["regressed", "still_failing", "FAIL"].includes(value)) return "bad";
    if (["PASS", "improved"].includes(value)) return "good";
    return value === "unchanged" ? "neutral" : "warn";
  }
  const label = value => value.toLowerCase().replaceAll("_", " ");
  function badge(node, value) {
    node.className = "tag " + tag(value);
    node.textContent = label(value);
    return node;
  }
  const mm = v => v == null ? "—" : (v > 0 && v < .01 ? "<0.01" : v.toFixed(2)) + " mm";
  const time = v => v == null ? "—" : v.toFixed(3) + " s";
  const radians = value => value == null ? "—" :
    (value > 0 && value < .001 ? "<0.001" : value.toFixed(3)) + " rad";
  const angular = {scale:1, format:radians, unit:"rad", units:"radians"};
  const motionMetrics = {
    displacement_m: {title:"Displacement", scale:1000, format:mm, unit:"mm", units:"millimeters"},
    rotation_rad: {title:"Rotation", ...angular},
    tilt_rad: {title:"Tilt", ...angular}
  };
  const checkName = check => check.name ?? check.body;
  const builtin = check => check.version?.startsWith("faultline.mj/1:");
  const checkTitle = check => check.rule === "predicate" ? "Condition" :
    check.rule === "maximum" ? (builtin(check) ? "Peak across steps" : "Maximum") : motionMetrics[check.rule].title;
  function metricFor(check, before) {
    if (check.rule === "predicate") {
      return {title:"Condition", scale:1, predicate:true, unit:"state", units:"pass or fail",
        format:value => value == null ? "—" : value ? "Pass" : "Fail"};
    }
    if (check.rule === "maximum") {
      const unit = check.unit;
      const crossings = [check.value,check.first_observed?.value,before?.first_observed?.value]
        .filter(value => value > check.limit);
      let digits = 4;
      while (digits < 17 && crossings.some(value =>
        value.toPrecision(digits) === check.limit.toPrecision(digits))) digits++;
      return {title:checkTitle(check), scale:1, unit, units:unit, measured:true,
        format:value => value == null ? "—" : Number(value.toPrecision(digits)) + " " + unit};
    }
    const metric = motionMetrics[check.rule];
    if (check.rule !== "tilt_rad") return metric;
    const limit = check.limit;
    const crossings = [check.value, check.first_observed?.value, before?.first_observed?.value]
      .filter(value => value > limit);
    if (limit >= .001 && crossings.every(value => radians(value) !== radians(limit))) return metric;
    // Keep the first crossing visibly above the limit even for tiny angles.
    let digits = 6;
    while (digits < 17 && crossings.some(value => value.toPrecision(digits) === limit.toPrecision(digits))) digits++;
    const format = value => value == null ? "—" : Number(value.toPrecision(digits)) + " rad";
    return {...metric, format};
  }

  function showInsights(data) {
    const panel = $("insights");
    panel.replaceChildren();
    const task = data.transitions?.completion;
    const simulator = data.mode === "simulator";
    const follow = data.follow_up_seconds;
    $("filter").querySelector('[value="persistence"]').hidden = !follow;
    panel.hidden = !task || !data.paired || (!simulator && !follow && !task.changed);
    if (panel.hidden) return;
    const {counts:c} = data;
    function jump(parent, text, filter, tone, count) {
      const active = data.total > 1 && count > 0;
      const chip = el(active ? "button" : "span", count ? tone : "neutral", text);
      if (active) chip.onclick = () => {
        $("query").value = "";
        $("filter").value = filter;
        listCases();
        $("filter").focus();
      };
      parent.append(chip);
    }
    function group(title) {
      const block = el("div", "insight");
      block.append(el("div","sub",title));
      const row = el("div","insight-row");
      block.append(row);
      panel.append(block);
      return row;
    }
    const shifts = group("Task outcome changed on " + task.changed + " of " + task.paired + " starts");
    jump(shifts, task.lost + " lost", "lost", "bad", task.lost);
    jump(shifts, task.gained + " gained", "gained", "good", task.gained);
    function fraction(side, numerator, denominator) {
      const n = c[side + denominator];
      return n ? c[side + numerator] + " / " + n : "—";
    }
    const disturbed = group("Motion failures on completed tasks");
    const motion = side => fraction(side, "_completed_with_motion_failure", "_completion_passed");
    jump(disturbed, motion("baseline") + " → " + motion("candidate"), "disturbed", "",
      c.baseline_completed_with_motion_failure + c.candidate_completed_with_motion_failure);
    if (follow) {
      const loss = side => fraction(side, "_follow_up_failed", "_follow_up_checked");
      const persistence = group("Lost completion during " + follow + " s");
      jump(persistence, loss("baseline") + " → " + loss("candidate"), "persistence", "",
        c.baseline_follow_up_failed + c.candidate_follow_up_failed);
      persistence.append(el("span","sub","At end  " + c.baseline_lost_at_end + " → " + c.candidate_lost_at_end));
    }
  }

  function render(data) {
    report = data;
    $("report").hidden = $("download").hidden = false;
    $("report").classList.toggle("one-pair", data.total === 1);
    $("empty").hidden = true;
    const builds = data.mode === "simulator" && data.cases.find(row => !row.problem)?.changes;
    const baseline = builds ? builds.baseline_engine : data.labels.baseline;
    const candidate = builds ? builds.candidate_engine : data.labels.candidate;
    $("baseline").textContent = baseline;
    $("candidate").textContent = candidate;
    document.title = "Faultline · " + baseline + " → " + candidate;
    badge($("status"), data.verdict);
    $("gate").textContent = data.gate === "all" ? "Gate on any failure" : "Gate on newly failing checks";
    $("stats").replaceChildren();
    const counts = data.counts;
    $("totals").textContent = data.paired ? "Task completed  " + counts.baseline_completion_passed + " → " +
      counts.candidate_completion_passed + "   ·   Within limits  " + counts.baseline_constraint_passed +
      " → " + counts.candidate_constraint_passed + "   ·   Out of " + data.paired + " matched" : "";
    if (data.total === 1 && data.paired) {
      const task = data.cases[0].candidate.completion_id;
      $("totals").textContent = task ? "Completion check · " + task : "One matched start";
    }
    if (builds) $("totals").textContent += "   ·   Same policy ID";
    showInsights(data);
    for (const [name, value, tone] of [
      ["Matched cases", data.paired, ""], ["Regressed", counts.regressed, "bad"],
      ["Improved", counts.improved, "good"], ["Still failing", counts.still_failing, "bad"],
      ["Inconclusive", counts.inconclusive, "warn"],
    ]) {
      const stat = el("div", "stat");
      const score = el("strong", value ? tone : "neutral", value);
      if (name === "Matched cases") score.append(el("small", "", " / " + data.total));
      stat.append(el("span", "sub", name), score);
      $("stats").append(stat);
    }
    const messages = [...data.issues];
    if (data.gate === "regressions" && counts.candidate_failed && !counts.regressed) {
      messages.push("Candidate failures remain. An already failing check can get worse without blocking this gate.");
    }
    $("issues").textContent = messages.join(". ");
    $("issues").hidden = !messages.length;
    $("schema").textContent = "Faultline  /  " + data.schema;
    rows = data.cases.slice().sort((a,b) => order.indexOf(a.change) - order.indexOf(b.change));
    selected = rows[0];
    $("filter").value = "all";
    $("query").value = "";
    listCases();
    $("list").scrollTop = 0;
  }

  function matches(row, filter) {
    if (filter === "all" || filter === row.change) return true;
    if (row.problem) return false;
    const {baseline:a, candidate:b} = row;
    if (filter === "lost") return a.completion === "PASS" && b.completion === "FAIL";
    if (filter === "gained") return a.completion === "FAIL" && b.completion === "PASS";
    if (filter === "disturbed") return [a,b].some(side => side.completion === "PASS" && side.constraint === "FAIL");
    if (filter === "persistence") return [a,b].some(side => side.follow_up?.outcome === "FAIL");
    return false;
  }

  function listCases() {
    const filter = $("filter").value;
    const query = $("query").value.toLowerCase().trim();
    const visible = rows.filter(row => matches(row,filter) &&
      row.case.toLowerCase().includes(query));
    $("resultCount").textContent = visible.length + " of " + rows.length;
    const list = $("list");
    list.replaceChildren();
    if (!visible.includes(selected)) selected = visible[0];
    let start = 0;
    function more() {
      const page = visible.slice(start, start + 100);
      for (const row of page) {
        const button = el("button");
        button.append(el("span", "", row.case), badge(el("span"), row.change));
        if (selected === row) button.setAttribute("aria-current","true");
        button.onclick = () => {
          list.querySelector("[aria-current]")?.removeAttribute("aria-current");
          button.setAttribute("aria-current","true");
          selected = row;
          showCase();
        };
        list.append(button);
      }
      start += page.length;
      if (visible.length > start) {
        const next = el("button", "", "Show more cases");
        next.onclick = () => { next.remove(); more(); };
        list.append(next);
      }
    }
    more();
    if (!visible.length) list.append(el("p", "sub", "No cases match these filters."));
    showCase();
  }

  function describe(row) {
    const {baseline:a, candidate:b} = row;
    const messages = [];
    if (a.completion === "PASS" && b.completion === "PASS") {
      messages.push("Both runs completed the task.");
    } else if (a.completion !== b.completion && a.task && b.task) {
      const baselinePass = a.completion === "PASS";
      const passed = baselinePass ? a.task : b.task;
      const failed = baselinePass ? b.task : a.task;
      messages.push("The " + (baselinePass ? "baseline" : "candidate") + " finished in " +
        time(passed.elapsed_s) + ". The " + (baselinePass ? "candidate" : "baseline") +
        " timed out after " + time(failed.elapsed_s) + ".");
    } else if (a.completion !== b.completion) {
      messages.push("Only the " + (a.completion === "PASS" ? "baseline" : "candidate") + " completed the task.");
    } else {
      messages.push("Neither run completed the task.");
    }
    if (a.planned_samples && b.planned_samples &&
        (a.samples < a.planned_samples || b.samples < b.planned_samples)) {
      messages.push("The baseline ended at step " + (a.samples - 1) + " and the candidate at step " +
        (b.samples - 1) + ". Both could finish early within the " + (a.planned_samples - 1) +
        "-step budget.");
    }
    if (b.completion_failed_step != null) {
      messages.push("The candidate's completion signal was false at step " + b.completion_failed_step + " in the final hold window.");
    }
    for (const [name,run] of [["Baseline",a],["Candidate",b]]) {
      const result = run.follow_up;
      if (!result || result.first_loss_step == null) continue;
      messages.push(name + " lost completion after " + time(result.first_loss_s) +
        " (step " + result.first_loss_step + ") and " +
        (result.at_end ? "recovered by the last check." : "was still incomplete at the last check."));
    }
    const changeset = row.constraint_changes ?? row.motion_changes;
    if (changeset?.length) {
      for (const [change, verb] of [["regressed","New violation"],["improved","Fixed"]]) {
        const changes = changeset.filter(item => item.change === change);
        const grouped = new Map();
        for (const item of changes) {
          const name = checkName(item);
          if (!grouped.has(name)) grouped.set(name,[]);
          grouped.get(name).push(checkTitle(item).toLowerCase());
        }
        const affected = Array.from(grouped, ([name, rules]) =>
          rules.length === 1 && ["condition","maximum"].includes(rules[0]) ?
          name : name + " (" + rules.join(" and ") + ")");
        const heading = change === "regressed" && changes.length > 1 ? "New violations" : verb;
        if (affected.length) messages.push(heading + " · " + affected.join(", ") + ".");
      }
      return messages.join(" ");
    }
    const event = b.first_observed || a.first_observed;
    if (event) {
      const who = b.first_observed ? "candidate" : "baseline";
      if (event.name) {
        messages.push("The " + who + " failed " + event.name + " at step " + event.step + ".");
        return messages.join(" ");
      }
      const {title, scale, format, unit} = metricFor(event);
      const limit = format(scale * event.limit);
      const value = unit === "rad" ? " (" + format(event.value) + ")" : "";
      messages.push("The " + who + " exceeded the " + limit + " " + title.toLowerCase() + " limit for " +
        event.body + " at step " + event.step + value + ".");
    } else {
      messages.push("Both passed all constraints.");
    }
    return messages.join(" ");
  }

  function showCase() {
    const box = $("detail");
    box.replaceChildren();
    const row = selected;
    $("change").hidden = !row;
    $("case").textContent = row?.case === "episode" && report.total === 1 ?
      "Task and constraint checks" : row?.case || "No matching cases";
    if (!row) {
      box.append(el("p", "sub", "Clear the search or choose another filter."));
      return;
    }
    badge($("change"), row.change);
    const {baseline:a, candidate:b, identity} = row;
    if (row.problem) {
      const notes = [row.problem];
      if (row.changes) {
        const d = row.changes;
        if (d.simulator_changed) notes.push(d.baseline_engine + " → " + d.candidate_engine);
        const changed = [["policy","policy"], ["environment","environment"],
          ["configuration","configuration"], ["scene","scene or rules"], ["start","start or seed"]]
          .filter(([field]) => d[field + "_changed"]).map(([,name]) => name);
        if (changed.length) notes.push("Changed " + changed.join(", "));
      }
      for (const side of ["baseline", "candidate"]) {
        for (const issue of row[side]?.issues || []) notes.push(side + " · " + issue);
      }
      box.append(el("p", "problem", notes.join(" · ")));
      if (!a || !b) return;
      if ([a,b].some(run => run.checks?.some(check => check.name))) {
        for (const [label, run] of [["Baseline",a],["Candidate",b]]) {
          const failure = run.first_observed;
          if (failure) box.append(el("p","description",label + " · " + checkName(failure) +
            " failed at step " + failure.step + "."));
        }
        return;
      }
    } else {
      box.append(el("p", "description", describe(row)));
    }
    const first = b.first_observed || a.first_observed;
    const taskView = a.task && b.task && !first && (a.completion === "FAIL" || b.completion === "FAIL");
    const builds = row.changes?.version_changed ? identity.engine + " → " + row.changes.candidate_engine : identity.engine;
    const info = el("div","provenance",builds + "   /   " + (1000 * b.dt).toLocaleString("en-US",{maximumSignificantDigits:5}) +
      " ms per step   /   " + b.samples.toLocaleString("en-US") + " candidate samples");
    if (row.candidate_identity) {
      const ids = [identity,row.candidate_identity];
      const text = (name, read) => {
        const values = ids.map(read);
        if (values.some(value => value != null)) {
          info.append(el("div","",name + "  " + (values[0] === values[1] ? values[0] :
            values.map(value => value ?? "unknown").join(" → "))));
        }
      };
      text("Seed", id => id.seed);
      text("Checkpoint", id => id.checkpoint_revision?.slice(0,12));
      text("Initial state", id => id.initial_state_sha256?.slice(0,12));
      if (row.matched_on === "assigned" && row.changes.recorded_start_changed) {
        info.append(el("div","","Same assigned reset, different recorded start"));
      }
      if (row.procedure) info.append(el("div","","Follow-up  " + row.procedure));
    }
    if (!row.problem && !taskView && a.checks && b.checks) {
      if (a.follow_up?.timeline || b.follow_up?.timeline) showFollowUp(box, a, b);
      showChecks(box, row);
      box.append(info);
      return;
    }
    const metrics = el("div", "metrics");
    const firstLabel = !b.first_observed && first ? "Baseline violation" : "First violation";
    const closeCount = t => t.close_commands + " / " + t.controls;
    const readings = taskView ?
      [["Baseline lift",mm(a.task.peak_rise_mm)],["Candidate lift",mm(b.task.peak_rise_mm)],
        ["Candidate closes",closeCount(b.task)]] :
      [[firstLabel,time(first?.seconds)],["Candidate peak",mm(b.peak_mm)],["Last sample",mm(b.last_mm)]];
    for (const [name,value] of readings) {
      const metric = el("div","metric");
      metric.append(el("div","sub",name), el("strong","",value));
      metrics.append(metric);
    }
    box.append(metrics);
    if (!row.problem && a.movement && b.movement && (taskView || a.body === b.body)) {
      const heading = el("div", "reading");
      const legend = el("div", "legend");
      legend.append(el("span","","Baseline"), el("span","","Candidate"));
      const title = taskView ? "Lift above start · " + b.task.target : "Displacement · " + b.body;
      heading.append(el("strong","",title), legend);
      const graph = el("div");
      box.append(heading, graph);
      plot(graph,a,b,taskView);
    } else if (a.body !== b.body) {
      box.append(el("p","sub","Measurements concern different objects. Baseline · " + a.body + " / Candidate · " + b.body));
    } else if (!a.movement || !b.movement) {
      box.append(el("p","sub","For a step plot, compare this individual pair. " + b.body));
    }
    const table = el("table");
    const header = el("tr");
    for (const title of ["Check","Baseline","Candidate"]) header.append(el("th","",title));
    table.append(header);
    for (const [name,field] of [["Task completion","completion"],["Movement limits","constraint"],["Peak displacement","peak_mm"]]) {
      const line = el("tr");
      line.append(el("th","",name));
      for (const side of [a,b]) {
        line.append(field === "peak_mm" ? el("td","",mm(side[field])) : el("td",tag(side[field]),side[field]));
      }
      table.append(line);
    }
    if (taskView) {
      for (const [name,format] of [["Close commands",closeCount],["Elapsed time",t => time(t.elapsed_s)]]) {
        const line = el("tr");
        line.append(el("th","",name),el("td","",format(a.task)),el("td","",format(b.task)));
        table.append(line);
      }
    }
    box.append(table,info);
  }

  function showFollowUp(box, a, b) {
    const panel = el("div","continuation");
    const heading = el("div","reading");
    heading.append(el("strong","","After task completion"),
      el("span","sub","0 → +" + report.follow_up_seconds + " s"));
    panel.append(heading);
    for (const [name, run] of [["Baseline",a],["Candidate",b]]) {
      const follow = run.follow_up;
      const row = el("div","control-row");
      row.append(el("span","sub",name));
      if (follow?.timeline) {
        const strip = el("div","control-strip");
        strip.setAttribute("role","img");
        strip.setAttribute("aria-label", name + " · " + follow.observed + " controls · " +
          (follow.first_loss_step == null ? "Complete throughout" : "First loss after " + time(follow.first_loss_s)));
        Array.from(follow.timeline).forEach((bit,i) => {
          const mark = el("span",bit === "1" ? "held" : "lost");
          mark.title = name + " · +" + time(follow.seconds*(i+1)/follow.expected) +
            (bit === "1" ? " · Complete" : " · Incomplete");
          strip.append(mark);
        });
        row.append(strip);
      } else {
        row.append(el("span","sub","No primary success"));
      }
      panel.append(row);
    }
    panel.append(el("div","sub","Each mark is one control check. Short orange marks indicate lost completion."));
    box.append(panel);
  }

  function showChecks(box, row) {
    const {baseline:a, candidate:b} = row;
    const key = check => JSON.stringify([checkName(check), check.rule]);
    const previous = new Map(a.checks.map(check => [key(check), check]));
    const changes = new Map((row.constraint_changes || row.motion_changes || []).map(item => [key(item), item.change]));
    const event = row.first_new_constraint || row.first_new_motion || b.first_observed || a.first_observed;
    const rank = check => changes.get(key(check)) === "regressed" ? 0 :
      check.outcome === "FAIL" ? 1 : changes.get(key(check)) === "improved" ? 2 : 3;
    const checks = b.checks.slice().sort((x,y) => rank(x) - rank(y) ||
      Number(key(y) === key(event || {})) - Number(key(x) === key(event || {})));
    const heading = el("div","reading");
    const title = el("strong");
    const legend = el("div","legend");
    legend.append(el("span","","Baseline"),el("span","","Candidate"));
    heading.append(title,legend);
    const graph = el("div");
    const reading = el("p","rule-reading");
    reading.setAttribute("aria-live","polite");
    const table = el("table","checks");
    const header = el("tr");
    for (const text of ["Check","Baseline","Candidate"]) header.append(el("th","",text));
    const completion = el("tr");
    completion.append(el("th","","Task completion"));
    for (const run of [a,b]) completion.append(el("td",tag(run.completion),run.completion));
    table.append(header,completion);
    if (a.follow_up || b.follow_up) {
      const through = el("tr"), endpoint = el("tr");
      through.append(el("th","","Stayed complete for " + report.follow_up_seconds + " s"));
      endpoint.append(el("th","","Complete at +" + report.follow_up_seconds + " s"));
      for (const run of [a,b]) {
        const follow = run.follow_up;
        through.append(el("td",follow ? tag(follow.outcome) : "neutral",follow?.outcome || "—"));
        endpoint.append(el("td","",!follow ? "—" : follow.at_end ? "Yes" : "No"));
      }
      table.append(through,endpoint);
    }
    box.append(heading,graph,reading,table);
    const buttons = new Map();
    function select(check) {
      selectedRule.set(row,key(check));
      for (const [id,button] of buttons) button.setAttribute("aria-pressed",String(id === key(check)));
      const before = previous.get(key(check));
      const metric = metricFor(check,before);
      const {scale, format} = metric;
      title.textContent = checkName(check) + " · " + metric.title;
      const first = check.first_observed || before.first_observed;
      const who = check.first_observed ? "Candidate" : "Baseline";
      reading.textContent = "Limit " + format(scale * check.limit) + (!first ? " · Both within limit" :
        first.step === 0 ? " · " + who + " exceeded the limit at step 0 (initial state)" :
        " · " + who + " crossed at step " + first.step + " (" +
        time(first.step * (check.first_observed ? b : a).dt) + ")");
      const failed = check.first_observed ? check : before;
      if (failed.intervals_above_limit) {
        const n = failed.intervals_above_limit;
        reading.textContent += " · " + n + (n === 1 ? " excursion" : " excursions") +
          " · " + failed.samples_above_limit + " samples above the limit" +
          (failed.above_limit_at_end ? " · Above at the end" : " · Back within the limit at the end");
      }
      if (metric.predicate) {
        reading.textContent = "Required at every step" + (!first ? " · Both passed" :
          " · " + who + " failed at step " + first.step + " (" +
          time(first.step * (check.first_observed ? b : a).dt) + ")");
      }
      if (metric.measured && first) reading.textContent += " · Measured " + format(first.value);
      if (check.name) {
        reading.textContent += builtin(check)
          ? " · MuJoCo measurement v1" : " · Rule version " + check.version;
      }
      if (check.rule === "tilt_rad" && check.local_up) {
        if (first) reading.textContent += " · Measured " + format(first.value);
        const axis = check.local_up.map(v => Number(v.toPrecision(4))).join(", ");
        reading.textContent += " · Local up (" + axis + ") against world +Z";
      }
      if (check.curve && before.curve) {
        const series = (run,item) => ({
          dt:run.dt, samples:run.samples, limit:scale * item.limit, peak:scale * item.peak,
          movement:item.curve.map(([step,value]) => [step,scale * value]),
          first_observed:item.first_observed && {step:item.first_observed.step,
            seconds:item.first_observed.step * run.dt}
        });
        plot(graph,series(a,before),series(b,check),false,metric);
      } else {
        graph.replaceChildren(el("p","sub","Compare this individual pair for a step plot."));
      }
    }
    for (const check of checks) {
      const before = previous.get(key(check));
      const line = el("tr");
      const name = el("th");
      const button = el("button");
      const {title, scale, format} = metricFor(check,before);
      const label = title.toLowerCase();
      button.append(el("strong","",checkName(check)),el("span","sub",label));
      button.setAttribute("aria-label","Plot " + checkName(check) + " " + label);
      button.onclick = () => select(check);
      buttons.set(key(check),button);
      name.append(button);
      line.append(name);
      for (const item of [before,check]) {
        const cell = el("td",tag(item.outcome));
        const value = item.rule === "predicate" ?
          item.failed_samples + (item.failed_samples === 1 ? " failed step" : " failed steps") :
          format(item.peak == null ? null : scale * item.peak);
        cell.append(el("span","",value),
          el("small","",item.outcome === "PASS" ? "Pass" : "Fail"));
        line.append(cell);
      }
      table.append(line);
    }
    table.createCaption().textContent = "Select a check to plot its readings";
    select(checks.find(check => key(check) === selectedRule.get(row)) || checks[0]);
  }

  function plot(box,a,b,taskView,metric=motionMetrics.displacement_m) {
    const width = Math.max(235, box.clientWidth);
    const height = width < 480 ? 174 : 196;
    const end = Math.max((a.samples - 1) * a.dt, (b.samples - 1) * b.dt, b.dt);
    const limit = b.limit ?? b.limit_mm;
    const {title, format, unit, units} = metric;
    const curve = run => taskView ? run.lift : run.movement;
    const low = run => curve(run).reduce((v, point) => Math.min(v, point[1]), 0);
    const minimum = metric.measured ? Math.min(limit, low(a), low(b)) : 0;
    const maximum = metric.predicate ? 1 : taskView ? Math.max(a.task.peak_rise_mm,b.task.peak_rise_mm,1) :
      Math.max(limit, a.peak ?? a.peak_mm, b.peak ?? b.peak_mm,
        title === "Tilt" || metric.measured ? 0 : .001);
    // Normalize before adding plot padding. Numeric rules may use signed readings.
    const span = Math.max(Math.abs(minimum), maximum) || 1;
    const min = minimum / span * 1.1;
    const max = metric.predicate || (maximum === 0 && minimum === 0) ? 1 : maximum / span * 1.16;
    const x = t => 49 + (width - 70) * t / end;
    const yNorm = v => height - 29 - (height - 46) * (v-min) / (max-min);
    const y = m => yNorm(m / span);
    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    function add(type, attrs, text) {
      const node = document.createElementNS(svg.namespaceURI, type);
      for (const [k,v] of Object.entries(attrs)) node.setAttribute(k,v);
      if (text !== undefined) node.textContent = text;
      svg.append(node);
      return node;
    }
    svg.setAttribute("viewBox", "0 0 " + width + " " + height);
    svg.setAttribute("class","chart");
    svg.setAttribute("role","img");
    svg.setAttribute("aria-label",metric.predicate ? "Predicate pass and fail samples over time in seconds." :
      taskView ? "Lift above the starting height in millimeters over time in seconds." :
      title + " in " + units +
      " over time in seconds. The limit is " + format(limit) + ".");
    const text = (tx, ty, s, anchor, color) => add("text", {x:tx, y:ty, fill:color || "currentColor", "text-anchor":anchor || "middle"},s);
    const line = (x1,y1,x2,y2,stroke,dash="none") => add("line",{x1,y1,x2,y2,stroke,"stroke-dasharray":dash});
    const intervals = metric.predicate ? 1 : 4;
    for (let i=0; i<=intervals; i++) {
      const v = min + (max-min) * i / intervals;
      line(x(0),yNorm(v),x(end),yNorm(v),"#30383e");
      if (Number.isFinite(v * span))
        text(x(0)-9,yNorm(v)+4,metric.predicate ? format(v) : String(+(v*span).toPrecision(3)),"end");
    }
    const ticks = width < 440 ? 3 : 6;
    for (let i=0; i<=ticks; i++) {
      const t = end * i / ticks;
      text(x(t),height-7, +t.toPrecision(3) + "s");
    }
    const event = b.first_observed || a.first_observed;
    if (!taskView && !metric.predicate) {
      line(x(0),y(limit),x(end),y(limit),"#dbad63","5 4");
      const threshold = title === "Tilt" || metric.measured ? format(limit) : +limit.toPrecision(4)+" " + unit;
      const right = event && event.seconds < end / 2;
      text(right ? x(end)-5 : x(0)+5,y(limit)-7,threshold.length > 24 ? "Limit" : threshold + " limit",
        right ? "end" : "start","#efc47a");
    }
    for (const [run,color] of [[a, "#90baff"], [b, "#ff8155"]]) {
      if (metric.predicate) {
        for (const [s,m] of curve(run)) {
          add("circle",{cx:x(s * run.dt),cy:y(m),r:run === a ? 3.5 : 2,fill:color});
        }
        continue;
      }
      const points = curve(run).map(([s,m]) => x(s * run.dt)+","+y(m)).join(" ");
      add("polyline",{points,stroke:color,"stroke-width":2.3,fill:"none","stroke-linejoin":"round"});
    }
    if (event) {
      const color = b.first_observed ? "#ff8155" : "#90baff";
      const run = b.first_observed ? b : a;
      const location = run.movement.find(([s]) => s === event.step);
      line(x(event.seconds),yNorm(min),x(event.seconds),yNorm(max),color,"3 4");
      if (location) add("circle",{cx:x(event.seconds),cy:y(location[1]),r:4,stroke:"#15191d","stroke-width":2,fill:color});
    }
    const pointer = line(0,yNorm(min),0,yNorm(max),"#d7dfeb");
    pointer.setAttribute("visibility","hidden");
    const caption = "Hover for sampled readings · " + unit;
    const cursor = el("div","cursor",caption);
    svg.onpointermove = e => {
      const rect = svg.getBoundingClientRect();
      const px = Math.min(x(end), Math.max(x(0), (e.clientX - rect.left) * width / rect.width));
      const target = (px-x(0)) * end / (x(end)-x(0));
      pointer.setAttribute("x1",px);
      pointer.setAttribute("x2",px);
      pointer.setAttribute("visibility","visible");
      function nearest(run) {
        if (target > (run.samples-1)*run.dt) return "ended";
        const [s,m] = curve(run).reduce((p,v) => Math.abs(v[0]*run.dt-target)<Math.abs(p[0]*run.dt-target) ? v:p);
        return time(s*run.dt) + " · " + format(m);
      }
      cursor.textContent = "Baseline " + nearest(a) + "  /  Candidate " + nearest(b);
    };
    svg.onpointerleave = () => {
      cursor.textContent = caption;
      pointer.setAttribute("visibility","hidden");
    };
    box.replaceChildren(svg,cursor);
  }
  let timeout;
  window.addEventListener("resize", () => {
    clearTimeout(timeout);
    if (report) timeout = setTimeout(showCase,120);
  });
  $("query").oninput = $("filter").onchange = listCases;
  $("download").onclick = () => {
    const link = el("a");
    link.download = "comparison.json";
    link.href = URL.createObjectURL(new Blob([JSON.stringify(report)],{type:"application/json"}));
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
  };
  if (initial.report) {
    render(initial.report);
    if (initial.example) {
      const intro = $("example");
      intro.hidden = false;
      intro.querySelector("h2").textContent = initial.example.title;
      intro.querySelector("p").textContent = initial.example.description;
      $("mode").textContent = initial.example.mode || "Drawer demo · MuJoCo";
      $("status").setAttribute("aria-live","polite");
      const choices = initial.example.choices || ["Right route", "Center route"];
      for (const [index, result] of [initial.report, initial.example.alternative].entries()) {
        const button = el("button","",choices[index]);
        button.setAttribute("aria-pressed",String(result === initial.report));
        button.onclick = () => {
          for (const item of $("routes").children) item.setAttribute("aria-pressed",String(item === button));
          render(result);
        };
        $("routes").append(button);
      }
    }
    if (initial.clip) {
      $("video").hidden = false;
      $("watch").hidden = false;
      $("watch").onclick = () => $("video").scrollIntoView({block:"start"});
      $("clipName").textContent = initial.clip.name;
      $("clip").src = "data:video/mp4;base64," + initial.clip.video;
      $("saveClip").onclick = () => {
        const link = el("a");
        link.download = initial.clip.name;
        link.href = $("clip").src;
        link.click();
      };
    }
    return;
  }

  // The server provides identifiers only. No local filesystem paths are accepted.
  let token = "", active = 0, controllers = [], maxTrials = 0, choice = 0;
  $("mode").textContent = "Workspace";
  const notice = msg => { $("notice").textContent = msg; $("notice").hidden = !msg; };
  async function api(path, body) {
    const options = {headers:{},cache:"no-store",redirect:"error"};
    if (token) options.headers.Authorization = "Bearer " + token;
    if (body) {
      options.method = "POST";
      options.headers["Content-Type"] = "application/json";
      options.body = JSON.stringify(body);
    }
    const result = await fetch("/api/" + path,options);
    if (result.status === 401) {
      $("setup").close();
      $("authMessage").textContent = token ? "That token was rejected." : "";
      if (!$("auth").open) $("auth").showModal();
      token = "";
      throw new Error("Access token required");
    }
    const response = await result.json();
    if (!result.ok) throw new Error(response.error || "Request failed");
    return response;
  }
  const option = (id,title) => new Option(title,id);
  async function history(id) {
    const page = await api("comparisons");
    const entries = page.items;
    controllers = page.controllers;
    maxTrials = page.max_trials;
    $("modeChoice").hidden = !controllers.length;
    $("new").hidden = false;
    $("history").hidden = !entries.length;
    $("history").replaceChildren(...entries.map(item =>
      option(item.id, item.baseline + " → " + item.candidate + " · " + (item.verdict || item.status) +
        " · " + new Date(item.created_at).toLocaleString())));
    if (id) $("history").value = id;
    return entries;
  }
  async function openRun(id) {
    const ticket = ++active;
    $("empty").hidden = $("report").hidden = $("download").hidden = true;
    try {
      const result = await api("comparisons/" + id);
      if (ticket !== active) return;
      if (["running","queued"].includes(result.status)) {
        const detail = result.kind === "sweep" ? " · " + result.progress + " / " + result.min_pairs + " pairs" : "";
        notice(result.baseline + " → " + result.candidate + " · " + result.status + detail + "…");
        setTimeout(() => { if (ticket === active) openRun(id); },700);
        return;
      }
      if (result.status === "error") throw new Error(result.error);
      notice(result.output ? "Saved trials in " + result.output + " · seed " + result.seed : "");
      render(result.report);
      await history(id);
    } catch (error) { if (ticket === active) notice(error.message); }
  }
  async function initialize() {
    try {
      const entries = await history();
      if ($("auth").open) $("auth").close();
      notice("");
      if (entries.length) await openRun(entries[0].id);
      else $("empty").hidden = false;
    } catch (error) { notice(error.message); }
  }
  $("auth").oncancel = e => e.preventDefault();
  $("login").onsubmit = e => {
    e.preventDefault();
    token = $("password").value;
    $("password").value = "";
    initialize();
  };
  $("history").onchange = () => openRun($("history").value);
  $("cancel").onclick = () => $("setup").close();
  $("new").onclick = $("start").onclick = () => {
    $("setup").showModal();
    choose();
  };
  $("inputMode").onchange = choose;
  $("rule").onchange = () => {
    $("gateWarning").hidden = $("rule").value !== "regressions";
  };
  async function choose() {
    const ticket = ++choice;
    const fresh = $("inputMode").value === "fresh";
    $("guide").textContent = fresh ?
      "Run two built-in controllers on the same varied obstacle positions. Each trial saves two new recordings." :
      "Select two suites with matching case names or two individual recordings.";
    $("seedLabel").hidden = !fresh;
    $("seed").disabled = !fresh;
    $("limitName").textContent = fresh ? "Paired trials" : "Minimum matched cases";
    $("min").max = fresh ? maxTrials : 10000;
    $("min").value = fresh ? 10 : 1;
    $("submit").textContent = fresh ? "Run trials" : "Compare recordings";
    if (fresh) {
      for (const id of ["left","right"]) {
        $(id).replaceChildren(...controllers.map(name => option(name,name)));
      }
      $("right").selectedIndex = 1;
      $("formMessage").textContent = "";
      $("submit").disabled = false;
      return;
    }
    $("formMessage").textContent = "Looking for recordings…";
    $("submit").disabled = true;
    try {
      const items = [];
      let offset = 0;
      while ($("setup").open) {
        const page = await api("recordings?limit=500&offset=" + offset);
        if (ticket !== choice) return;
        items.push(...page.items.filter(item => item.kind !== "test"));
        offset += page.items.length;
        if (!page.items.length || offset >= page.total) break;
      }
      items.sort((a,b) => Number(b.kind==="suite") - Number(a.kind==="suite"));
      for (const id of ["left","right"]) {
        $(id).replaceChildren(...items.map(item =>
          option(item.id, item.id + (item.cases ? " · " + item.cases + " cases" : ""))));
      }
      if (!items.length && controllers.length) {
        $("inputMode").value = "fresh";
        return choose();
      }
      if (!items.length) throw new Error("No recordings found. Mount a folder containing your recording directories.");
      $("right").selectedIndex = Math.min(1,items.length-1);
      $("formMessage").textContent = "";
      $("submit").disabled = false;
    } catch (error) { if (ticket === choice) $("formMessage").textContent = error.message; }
  }
  $("options").onsubmit = async e => {
    e.preventDefault();
    $("submit").disabled = true;
    try {
      const fresh = $("inputMode").value === "fresh";
      const count = Number($("min").value);
      const extra = fresh ? {trials:count,seed:Number($("seed").value)} : {min_pairs:count};
      const job = await api(fresh ? "sweeps" : "comparisons",{
        baseline:$("left").value,candidate:$("right").value,gate:$("rule").value,...extra});
      $("setup").close();
      await history(job.id);
      await openRun(job.id);
    } catch (error) { $("formMessage").textContent = error.message; }
    finally { $("submit").disabled = false; }
  };
  initialize();
})();
