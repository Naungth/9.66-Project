import sys,json,subprocess,re; sys.path.insert(0,'src'); import stimuli, msa
from concurrent.futures import ThreadPoolExecutor
sc=stimuli.by_id()['explicit/tug-of-war_effort_team-explain-away-11-dec_win_how_much_explicit_continuous_variable']
p=msa.get_parse(sc); full=msa.program_prompt(sc,p,0)
ex=msa._examples(sc)
one=full
for e in ex[1:]: one=one.replace(e,'')
def call(prompt):
    o=subprocess.run(["claude","-p","--model","sonnet","--tools","","--output-format","json","--no-session-persistence","--strict-mcp-config","--setting-sources","","--system-prompt",msa.SYSTEM],input=prompt,capture_output=True,text=True,cwd='tmp')
    return json.loads(o.stdout).get('stop_reason')
i0=one.index(ex[0]); i1=i0+len(ex[0])
head, exa, tail = one[:i0], ex[0], one[i1:]
variants = {
 'one_example': one,
 'no_head': exa+tail,
 'no_tail_instr': head+exa+"\n\nNow write a WebPPL model for this scenario:\n"+sc.text,
 'no_scale_note': one.replace(msa.SCALE_NOTE,''),
 'no_parse': one.replace(p['text'],''),
 'no_step1': re.sub(r'STEP 1\..*?STEP 2\. After the scratchpad, ', '', one, flags=re.S),
 'example_no_model': head+exa.split('<START_WEBPPL_MODEL>')[0]+tail,
 'example_no_scratch': head+re.sub(r'<START_SCRATCHPAD>.*?<END_SCRATCHPAD>','',exa,flags=re.S)+tail,
}
with ThreadPoolExecutor(8) as ex_:
    for k,r in zip(variants, ex_.map(call, variants.values())): print(k, r)
