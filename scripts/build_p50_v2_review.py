#!/usr/bin/env python3
"""Build a self-contained review sheet from the two unmodified V2 model runs."""

import html
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.paper_loader import load_inputs
from src.validation import ROOT, parse_json, read_jsonl, validate_record

FOLDER = ROOT / "data/experiments/p50_v2"
OUTPUT = ROOT / "reports/p50_v2_model_review.html"
TEXT_OUTPUT = ROOT / "reports/p50_v2_model_review.txt"

HTML = r"""<!doctype html>
<html lang="ru"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Статья 50 — новые claims: проверка ответов LLM и агента</title>
<style>
:root{font-family:system-ui,sans-serif;color:#182332;background:#f3f5f8;line-height:1.55}
body{max-width:1220px;margin:30px auto;padding:0 18px 60px}h1,h2,h3{line-height:1.25}
h1{font-size:28px}h2{font-size:22px}h3{font-size:18px}p{overflow-wrap:anywhere}
a{color:#1456a0}article,.box{background:white;border:1px solid #d4dce6;border-radius:10px;padding:22px;margin:20px 0}
.notice{padding:14px 18px;border-left:4px solid #bd8700;background:#fff5d8}.muted{color:#526174;font-size:14px}
.methods{display:grid;grid-template-columns:1fr 1fr;gap:18px}.method{border:1px solid #d4dce6;border-radius:8px;padding:16px;min-width:0}
.badge{display:inline-block;padding:3px 9px;background:#eaf0f8;border-radius:5px;font-weight:650}
.difference{background:#fff0dd}.source{white-space:pre-wrap;font:13px/1.6 ui-monospace,monospace;background:#f4f6f9;padding:14px;overflow-wrap:anywhere}
table{border-collapse:collapse;width:100%;background:white}td,th{text-align:left;border:1px solid #d4dce6;padding:9px;vertical-align:top}
label{display:block;margin:12px 0 5px;font-size:14px;font-weight:600}input:not([type=checkbox]),select,textarea{box-sizing:border-box;width:100%;font:14px/1.5 system-ui;padding:8px;border:1px solid #9cabbc;border-radius:5px;background:white}
textarea{min-height:66px;resize:vertical}.check{font-weight:500}button{font:600 14px system-ui;background:#195c9e;color:white;border:0;border-radius:6px;padding:11px 16px;cursor:pointer;margin:5px 6px 5px 0}
summary{cursor:pointer;font-weight:600}details{margin:14px 0}.eids a{display:inline-block;margin-right:10px}.toolbar{position:sticky;top:0;background:#f3f5f8ee;backdrop-filter:blur(4px);padding:10px 0;z-index:2}.error{color:#a71818;font-weight:600}
@media(max-width:760px){.methods{grid-template-columns:1fr}h1{font-size:23px}article{padding:16px}}
@media print{.toolbar,button,.review-form{display:none}body{max-width:none;background:white;font-size:11px}.method{break-inside:avoid}.methods{display:block}}
</style>
<h1>Статья №50: новые шесть claims</h1>
<p>Flaw or Artifact? Rethinking Prompt Sensitivity in Evaluating LLMs — финальный PDF EMNLP 2025.</p>
<p class="notice"><b>Это исходные ответы моделей, а не предложенные исправления ассистента.</b>
Все человеческие решения пока пусты. Формулировки V2 имеют новые ID и не заменяют прежние ответы или их подтверждения.
Ваши будущие доказательства и вердикты в запросы моделей не передавались.</p>
<p class="muted">Обе системы получили одинаковые русские формулировки. Английская версия и короткая цитата сохранены для удобства человека;
короткая цитата не передавалась как заранее выбранное evidence. Страницы ниже — номера страниц PDF с единицы.</p>
<div class="box" id="run-info"></div>
<div class="box"><b>Как читать вердикты:</b> warranted — подтверждено; overclaimed — доказательства поддерживают более узкий вывод;
contradicted — данные прямо противоречат; insufficient — доказательств недостаточно. Confidence — собственная некалиброванная оценка модели.</div>
<div id="overview"></div>
<div class="box"><label for="reviewer">Ваш ID участника для сохранения проверки</label>
<input id="reviewer" placeholder="Укажите свой ID; заранее он не заполнен">
<p class="muted">Поле времени заполняйте только по фактическому замеру. Пустое значение сохраняется как null, без вымышленного нуля;
это ограничение для числовой схемы курса. Эти ответы относятся к «LLM/агент + человек», а не к независимой ручной разметке до модели.</p></div>
<div class="toolbar"><button id="download">Скачать мои решения в JSON</button><button id="save">Сохранить черновик в браузере</button>
<span id="progress"></span><p id="feedback" aria-live="polite"></p></div>
<section id="static-review">__STATIC_REVIEW__</section>
<noscript><p class="notice">Ответы и доказательства доступны без JavaScript. Поля проверки и скачивание JSON требуют JavaScript.</p></noscript>
<main id="claims"></main>
<div class="box"><h2>Проверить другой блок статьи</h2><label for="lookup">ID блока</label>
<input id="lookup" placeholder="Например, b0033"><button id="lookup-button">Показать блок</button><div id="lookup-result"></div></div>
<script id="payload" type="application/json">__PAYLOAD__</script>
<script>
'use strict';
const data=JSON.parse(document.getElementById('payload').textContent);
const blocks=new Map(data.paper.blocks.map(block=>[block.bid,block]));
const models=[['llm','Обычная LLM'],['agent','Агент']];
const labels=['warranted','overclaimed','contradicted','insufficient'];
const forms=[];
function node(tag,text,className){const element=document.createElement(tag);if(text!==undefined)element.textContent=text;if(className)element.className=className;return element;}
function paragraph(parent,label,text){const p=node('p');p.append(node('b',label+' '),document.createTextNode(text));parent.append(p);}
function field(parent,labelText,control){const id='field-'+forms.length+'-'+parent.querySelectorAll('input,select,textarea').length;control.id=id;const label=node('label',labelText);label.htmlFor=id;parent.append(label,control);return control;}
function showBlock(parent,block){paragraph(parent,block.bid+' · PDF стр. '+block.page,block.section||'');const p=node('p');const local=node('a','Открыть исходный PDF');local.href='../data/sources/'+data.paper.paper_id+'.pdf#page='+encodeURIComponent(block.page);local.target='_blank';local.rel='noopener';const official=node('a','PDF на ACL Anthology');official.href=data.paper.source.url+'#page='+encodeURIComponent(block.page);official.target='_blank';official.rel='noopener';p.append(local,document.createTextNode(' · '),official);parent.append(p,node('div',block.text,'source'));}
const runs=data.manifest.runs;
const runInfo=document.getElementById('run-info');
paragraph(runInfo,'Модель:',data.model+'; провайдер '+data.provider+'.');
paragraph(runInfo,'Версия:',data.manifest.runtime+'; одинаковые код и настройки у обоих методов.');
paragraph(runInfo,'Вызовы:',runs.map(run=>(run.method==='baseline'?'LLM':'Агент')+': '+run.generation_calls).join('; ')+'.');
paragraph(runInfo,'Стоимость:', '$'+data.manifest.total_cost_usd.toFixed(6)+' за оба прогона.');
const table=node('table');const head=node('tr');['Claim','LLM','Агент','Совпадают?'].forEach(t=>head.append(node('th',t)));const thead=node('thead');thead.append(head);table.append(thead);const tbody=node('tbody');
for(const claim of data.claims){const left=data.llm[claim.instance_id],right=data.agent[claim.instance_id];const row=node('tr');const cell=node('td');const a=node('a',claim.display_number+'. '+claim.title_ru);a.href='#'+claim.instance_id;cell.append(a);row.append(cell,node('td',left.verdict),node('td',right.verdict),node('td',left.verdict===right.verdict?'Да':'Нет'));if(left.verdict!==right.verdict)row.className='difference';tbody.append(row);}
table.append(tbody);document.getElementById('overview').append(table);
for(const claim of data.claims){
 const article=node('article');article.id=claim.instance_id;article.append(node('h2',claim.display_number+'. '+claim.title_ru));
 paragraph(article,'ID:',claim.instance_id);paragraph(article,'Русский claim:',claim.claim_ru);paragraph(article,'English:',claim.claim_en);
 paragraph(article,'Место исходного claim, указанное вами:',claim.source_location);
 paragraph(article,'Короткая цитата, указанная вами:',claim.short_source_quote_from_user);
 const grid=node('div',undefined,'methods');
 for(const [method,title] of models){
  const raw=data[method][claim.instance_id];const box=node('section',undefined,'method');box.append(node('h3',title),node('span',raw.verdict,'badge'));
  paragraph(box,'Confidence:',String(raw.confidence));paragraph(box,'Объяснение модели:',raw.rationale_short);
  paragraph(box,'Issue tags:',raw.issue_tags.join(', ')||'Нет');
  const links=node('p',undefined,'eids');links.append(node('b','Найденные блоки: '));
  raw.predicted_eids.forEach(bid=>{const a=node('a',bid+' · стр. '+blocks.get(bid).page);a.href='#'+claim.instance_id+'-'+bid;links.append(a);});if(!raw.predicted_eids.length)links.append(document.createTextNode('Пустой список'));box.append(links);
  const review=node('div',undefined,'review-form');review.append(node('h3','Ваша проверка этого ответа'));
  const verdict=node('select');verdict.append(new Option('Выберите после проверки',''));labels.forEach(v=>verdict.append(new Option(v,v)));field(review,'Ваш вердикт',verdict);
  const evidence=node('textarea');evidence.value=raw.predicted_eids.join(', ');field(review,'Evidence ID: скопированы из модели, подтвердите или исправьте',evidence);
  const rationale=node('textarea');rationale.placeholder='Если исходное объяснение верно, можно оставить пустым — при подтверждении оно сохранится.';field(review,'Ваше объяснение / исправление',rationale);
  const minutes=node('input');minutes.type='number';minutes.min='0';minutes.step='0.1';minutes.placeholder='Не измерено / не указано';field(review,'Фактическое время проверки, минут',minutes);
  const reviewed=node('input');reviewed.type='checkbox';const label=node('label',undefined,'check');label.append(reviewed,document.createTextNode(' Я проверил этот ответ по статье'));review.append(label);
  forms.push({claim,method,raw,verdict,evidence,rationale,minutes,reviewed});box.append(review);grid.append(box);
 }
 article.append(grid);
 const sources=node('details');sources.append(node('summary','Тексты найденных блоков и ссылки на страницы PDF'));
 const ids=[...new Set([...data.llm[claim.instance_id].predicted_eids,...data.agent[claim.instance_id].predicted_eids])].sort();
 for(const bid of ids){const block=blocks.get(bid);const section=node('section');section.id=claim.instance_id+'-'+bid;const found=models.filter(([method])=>data[method][claim.instance_id].predicted_eids.includes(bid)).map(([,title])=>title);section.append(node('h3',bid+' — нашла: '+found.join(' и ')));showBlock(section,block);sources.append(section);}
 article.append(sources);document.getElementById('claims').append(article);
}
document.getElementById('static-review').remove();
function draft(){return {reviewer_id:document.getElementById('reviewer').value,answers:forms.map(f=>({instance_id:f.claim.instance_id,method:f.method,verdict:f.verdict.value,evidence:f.evidence.value,rationale:f.rationale.value,minutes:f.minutes.value,reviewed:f.reviewed.checked}))};}
function updateProgress(){document.getElementById('progress').textContent='Отмечено проверенными: '+forms.filter(f=>f.reviewed.checked).length+' / 12';}
document.addEventListener('change',updateProgress);updateProgress();
const storageKey='sciaudit-review-'+data.manifest.input_sha256;
document.getElementById('save').addEventListener('click',()=>{try{localStorage.setItem(storageKey,JSON.stringify(draft()));document.getElementById('feedback').textContent='Черновик сохранён только в этом браузере. Для передачи скачайте JSON.';}catch{document.getElementById('feedback').textContent='Браузер не разрешил локальное сохранение. Скачайте JSON.';}});
try{const saved=JSON.parse(localStorage.getItem(storageKey)||'null');if(saved){document.getElementById('reviewer').value=saved.reviewer_id||'';for(const answer of saved.answers||[]){const f=forms.find(x=>x.claim.instance_id===answer.instance_id&&x.method===answer.method);if(f){f.verdict.value=answer.verdict||'';f.evidence.value=answer.evidence||'';f.rationale.value=answer.rationale||'';f.minutes.value=answer.minutes||'';f.reviewed.checked=answer.reviewed===true;}}updateProgress();}}catch{}
document.getElementById('lookup-button').addEventListener('click',()=>{const target=document.getElementById('lookup-result');target.replaceChildren();const block=blocks.get(document.getElementById('lookup').value.trim());if(block)showBlock(target,block);else target.append(node('p','Такого ID в статье нет.'));});
document.querySelectorAll('a[href^="#HUA"]').forEach(a=>a.addEventListener('click',()=>{const target=document.getElementById(a.getAttribute('href').slice(1));if(target){const details=target.closest('details');if(details)details.open=true;}}));
document.getElementById('download').addEventListener('click',()=>{
 const feedback=document.getElementById('feedback');feedback.className='';const reviewer=document.getElementById('reviewer').value.trim();const records=[];
 try{
  if(forms.some(f=>f.reviewed.checked)&&!reviewer)throw new Error('Укажите ваш ID участника.');
  for(const f of forms){
   let annotation=null;
   if(f.reviewed.checked){
    if(!labels.includes(f.verdict.value))throw new Error(f.claim.instance_id+': выберите ваш вердикт.');
    const ids=[...new Set(f.evidence.value.split(/[\s,;]+/u).filter(Boolean))];
    if(ids.some(id=>!blocks.has(id)))throw new Error(f.claim.instance_id+': неизвестный evidence ID.');
    if(f.verdict.value!=='insufficient'&&!ids.length)throw new Error(f.claim.instance_id+': для этого вердикта нужны evidence ID.');
    const minutes=f.minutes.value===''?null:Number(f.minutes.value);if(minutes!==null&&(!Number.isFinite(minutes)||minutes<0))throw new Error('Время должно быть неотрицательным числом.');
    const rationale=f.rationale.value.trim()||f.raw.rationale_short;const changes=[];
    if(f.verdict.value!==f.raw.verdict)changes.push('verdict: '+f.raw.verdict+' -> '+f.verdict.value);
    const equal=ids.length===f.raw.predicted_eids.length&&ids.every(id=>f.raw.predicted_eids.includes(id));if(!equal)changes.push('supporting_eids: '+f.raw.predicted_eids.join(', ')+' -> '+ids.join(', '));
    if(rationale!==f.raw.rationale_short)changes.push('rationale: edited by reviewer');
    annotation={instance_id:f.claim.instance_id,method:f.method+'_corrected',verdict:f.verdict.value,supporting_eids:ids,rationale,annotator_id:reviewer,reviewer_id:null,review_status:'resolved',changes_from_raw:changes,human_minutes:minutes};
   }
   records.push({instance_id:f.claim.instance_id,method:f.method,status:annotation?'confirmed_by_reviewer':'pending',raw:f.raw,annotation,form_draft:{verdict:f.verdict.value,evidence:f.evidence.value,rationale:f.rationale.value,human_minutes:f.minutes.value}});
  }
  const payload={experiment:'HUA2025_V2',input_sha256:data.manifest.input_sha256,exported_utc:new Date().toISOString(),reviewer_id:reviewer||null,independent_partner_review_recorded:false,records};
  const url=URL.createObjectURL(new Blob([JSON.stringify(payload,null,2)+'\n'],{type:'application/json;charset=utf-8'}));const a=node('a');a.href=url;a.download='p50_v2_human_review.json';document.body.append(a);a.click();a.remove();URL.revokeObjectURL(url);
  feedback.textContent='JSON скачан. Записи без отметки проверки остаются pending; файлы проекта автоматически не изменяются.';
 }catch(error){feedback.className='error';feedback.textContent=error.message;}
});
</script></html>"""


def main():
    if TEXT_OUTPUT.exists():
        raise ValueError("Text review exists; refusing to overwrite possible review work")
    if OUTPUT.exists():
        raise ValueError("Review sheet exists; refusing to overwrite possible review work")
    manifest = parse_json((FOLDER / "manifest.json").read_text())
    if manifest["status"] != "complete":
        raise ValueError("Both model runs must complete before building the review sheet")
    inputs, papers = load_inputs(FOLDER / "inputs.jsonl", ROOT)
    metadata = parse_json((FOLDER / "claims_metadata.json").read_text())
    by_id = {row["instance_id"]: row for row in inputs}
    if len(inputs) != 6 or {row["instance_id"] for row in metadata} != set(by_id):
        raise ValueError("Expected all six V2 claims")
    outputs = {}
    for method, name in [("llm", "llm_raw.jsonl"), ("agent", "agent_raw.jsonl")]:
        rows = read_jsonl(FOLDER / name)
        if len(rows) != 6 or {r["instance_id"] for r in rows} != set(by_id):
            raise ValueError("Model output coverage mismatch")
        for row in rows:
            item = by_id[row["instance_id"]]
            validate_record(row, "prediction", papers[item["article_path"]])
        outputs[method] = {row["instance_id"]: row for row in rows}
    config = parse_json((ROOT / manifest["config"]).read_text())
    payload = {
        "manifest": manifest,
        "model": config["model"],
        "provider": config["expected_provider"],
        "paper": next(iter(papers.values())),
        "claims": metadata,
        **outputs,
    }
    serialized = (
        json.dumps(payload, ensure_ascii=False, allow_nan=False)
        .replace("&", r"\u0026")
        .replace("<", r"\u003c")
        .replace(">", r"\u003e")
        .replace("\u2028", r"\u2028")
        .replace("\u2029", r"\u2029")
    )
    static, text = static_review(payload)
    OUTPUT.write_text(
        HTML.replace("__PAYLOAD__", serialized).replace("__STATIC_REVIEW__", static),
        encoding="utf-8",
    )
    TEXT_OUTPUT.write_text(text, encoding="utf-8")
    print(f"Saved {OUTPUT}")
    print(f"Saved {TEXT_OUTPUT}")


def static_review(payload):
    """The raw results remain readable even when a viewer disables JavaScript."""
    blocks = {block["bid"]: block for block in payload["paper"]["blocks"]}
    escape = html.escape
    pieces = []
    lines = [
        "СТАТЬЯ 50 — НОВЫЕ ШЕСТЬ CLAIMS (HUA2025_V2)",
        "Исходные ответы LLM и агента. Человеческой проверки пока нет.",
        "Русские формулировки переданы обеим системам без ручных evidence и вердиктов.",
        "Старые claims/подтверждения не заменены этими результатами.",
        "Модель: " + payload["model"] + "; провайдер: " + payload["provider"],
        "Страницы — страницы PDF с единицы.",
        "",
    ]
    for claim in payload["claims"]:
        identifier = claim["instance_id"]
        title = str(claim["display_number"]) + ". " + claim["title_ru"]
        pieces.append("<article><h2>" + escape(title) + "</h2>")
        lines.extend(
            [
                "=" * 76,
                title,
                identifier,
                claim["claim_ru"],
                claim["claim_en"],
                "Место claim: " + claim["source_location"],
                "",
            ]
        )
        pieces.append("<p><b>Claim:</b> " + escape(claim["claim_ru"]) + "</p>")
        pieces.append("<p>" + escape(claim["claim_en"]) + "</p>")
        evidence = set()
        for method, label in [("llm", "Обычная LLM"), ("agent", "Агент")]:
            raw = payload[method][identifier]
            evidence.update(raw["predicted_eids"])
            pieces.append("<h3>" + label + ": " + escape(raw["verdict"]) + "</h3>")
            pieces.append("<p>Confidence: " + str(raw["confidence"]) + "</p>")
            pieces.append("<p>" + escape(raw["rationale_short"]) + "</p>")
            pieces.append("<p>Evidence: " + escape(", ".join(raw["predicted_eids"])) + "</p>")
            pieces.append(
                "<p>Issue tags: " + escape(", ".join(raw["issue_tags"]) or "нет") + "</p>"
            )
            lines.extend(
                [
                    label + ": " + raw["verdict"],
                    "Confidence: " + str(raw["confidence"]),
                    raw["rationale_short"],
                    "Evidence: " + ", ".join(raw["predicted_eids"]),
                    "Issue tags: " + (", ".join(raw["issue_tags"]) or "нет"),
                    "",
                ]
            )
        pieces.append("<details><summary>Найденные фрагменты первоисточника</summary>")
        for bid in sorted(evidence):
            block = blocks[bid]
            label = bid + " · PDF стр. " + str(block["page"]) + " · " + block.get("section", "")
            pieces.append(
                "<h3>"
                + escape(label)
                + '</h3><pre class="source">'
                + escape(block["text"])
                + "</pre>"
            )
            lines.extend([label, block["text"], ""])
        pieces.append("</details></article>")
        lines.extend(
            [
                "ВАША ПРОВЕРКА LLM: вердикт ___; evidence ___; исправления ___; время ___",
                "ВАША ПРОВЕРКА АГЕНТА: вердикт ___; evidence ___; исправления ___; время ___",
                "",
            ]
        )
    return "\n".join(pieces), "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
