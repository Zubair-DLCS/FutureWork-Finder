"""Browser review of blinded reader CSVs. No model scores or network calls."""
import csv
import hashlib
import io
import re

FIELDS = ['id','sentence','label','reason']


def parse(raw):
    reader = csv.DictReader(io.StringIO(raw.decode('utf-8-sig'),newline=''))
    if reader.fieldnames != FIELDS:
        raise ValueError('Select the original reader or adjudication CSV.')
    rows = {}
    for row in reader:
        uid = row['id']
        if (None in row or None in row.values() or not re.fullmatch('[a-f0-9]{64}',uid)
                or uid in rows or not row['sentence'].startswith('Text | ')
                or row['label'] not in ('','0','1','U')):
            raise ValueError('Invalid or duplicate row in reader CSV.')
        rows[uid] = row
    if not rows:
        raise ValueError('No sentences in this file.')
    return rows


def export(rows):
    buffer = io.StringIO(newline='')
    writer = csv.DictWriter(buffer,fieldnames=FIELDS)
    writer.writeheader()
    for row in rows.values():
        reason = row['reason']
        if reason.lstrip().startswith(('=', '+', '-', '@')):
            reason = "'"+reason
        writer.writerow(dict(row,reason=reason))
    return buffer.getvalue().encode('utf-8-sig')


def show(st):
    st.title('Sentence review')
    st.write('Does the sentence propose a specific research action that remains to be done?')
    with st.expander('How to decide'):
        st.write('**Yes** — The authors propose a specific investigation, comparison or test.')
        st.write('**No** — Findings, limitations, practical advice and generic calls for research alone.')
        st.write('**Uncertain** — The sentence is broken or missing essential context. Explain why.')
    file = st.file_uploader('Open A.csv, B.csv or adjudicate.csv, including a saved copy',type='csv')
    if file is None:
        return
    raw = file.getvalue()
    state = st.session_state
    third = file.name.lower().startswith('adjudicate')
    if third:
        st.info('Third review. Explain every decision, including Yes and No.')
    key = str(third)+hashlib.sha256(raw).hexdigest()
    if state.get('review_source') != key:
        try:
            rows = parse(raw)
        except (ValueError,csv.Error) as error:
            st.error(str(error))
            return
        state.review_source = key
        state.answers = rows
        state.position = next((i for i,r in enumerate(rows.values()) if not r['label'] or ((third or r['label']=='U') and not r['reason'].strip())),0)
    rows = state.answers
    ids = list(rows)
    i = state.position
    uid = ids[i]
    row = rows[uid]
    def done(r):
        return bool(r['label'] and ((not third and r['label']!='U') or r['reason'].strip()))
    count = sum(done(r) for r in rows.values())
    st.progress(count/len(rows),text=f'{count} of {len(rows)} reviewed')
    st.caption(f'Sentence {i+1} of {len(rows)}')
    with st.container(border=True):
        st.text(row['sentence'][7:])
        st.caption('Saved decision · '+{'1':'Yes','0':'No','U':'Uncertain','':'Pending'}[row['label']])
    note = st.text_input('Decision reason' if third else 'Reason for uncertainty or optional note',value=row['reason'],key=key+uid)
    def advance():
        state.position = next((j%len(ids) for j in range(i+1,i+1+len(ids))
                               if not done(rows[ids[j%len(ids)]])),i)
    for col,label,value in zip(st.columns(3),['Yes','No','Uncertain'],['1','0','U']):
        if col.button(label,use_container_width=True,disabled=(third or value=='U') and not note.strip()):
            row.update(label=value,reason=note.strip())
            advance()
            st.rerun()
    prev,pending,nxt = st.columns(3)
    if prev.button('Previous',disabled=i==0):
        state.position -= 1
        st.rerun()
    if pending.button('Next pending',disabled=count==len(rows)):
        advance()
        st.rerun()
    if nxt.button('Next',disabled=i==len(rows)-1):
        state.position += 1
        st.rerun()
    if count==len(rows):
        st.success('Review complete. Download your CSV to keep it.')
    st.download_button('Download progress',export(rows),file.name,'text/csv',type='primary')
    st.caption('Choose a decision to save your note. Download before closing or switching files. Reopen the downloaded CSV to resume.')
