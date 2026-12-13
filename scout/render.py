from .schemas import MarketBrief


def _money(v, cur):
    return f"{cur} {v:,.0f}" if v is not None else "n/a"


def to_markdown(b: MarketBrief) -> str:
    r, rec, o, n = b.stats["demand"], b.recommendations, b.hiring_outlook, b.run_notes
    L = [f"# Talent Market Brief: {b.role} - {b.location}", "", "## Summary", b.summary, "", "## Insights"]
    for i in b.insights:
        L.append(f"- **[{i.confidence}]** {i.statement} _(n={i.postings_behind} postings; {i.confidence_reason})_")
    L += ["", "## Recommendations", f"- **Suggested title:** {rec.suggested_title}"]
    if rec.salary_band:
        s = rec.salary_band
        L.append(f"- **Salary band ({s.currency}/{s.period}):** {_money(s.low, s.currency)} - {_money(s.high, s.currency)} "
                 f"(median {_money(s.median, s.currency)}, from {s.based_on_postings} postings that disclose pay)")
    else:
        L.append("- **Salary band:** not enough postings disclose pay to recommend one")
    L += [f"- **Lead the job description with:** {', '.join(rec.top_skills) or 'n/a'}", "",
          "## Hiring outlook", f"**{o.rating}** - {o.reason}", "", "## Top employers"]
    L += [f"- {e['employer']}: {e['postings']}" for e in r["top_employers"]] or ["- n/a"]
    L += ["", "## Run notes", f"- Postings fetched: {n.postings_fetched}; analysed as relevant: {n.postings_analysed}; "
          f"broadening retries: {n.retries_used}"]
    for q in n.questions_asked:
        L.append(f"- Asked: {q.question} -> Answer: {q.answer}")
    L += [f"- Assumption: {a}" for a in n.assumptions] + [f"- Warning: {w}" for w in n.warnings]
    ev = b.stats.get("evidence", {})
    if ev.get("sources"):
        L += ["", "## Evidence (sample of source postings)"]
        for pid in ev["relevant_ids"][:10]:
            s = ev["sources"][pid]
            L.append(f"- {s['title']} - {s['company']} ({s['location']}) [{pid}]" + (f" {s['url']}" if s["url"] else ""))
        L.append(f"- Full posting-level evidence for every statistic is in brief.json under stats.evidence "
                 f"({len(ev['relevant_ids'])} relevant, {len(ev['salary_ids'])} with pay).")
    return "\n".join(L) + "\n"
