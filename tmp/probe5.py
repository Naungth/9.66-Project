import sys,json,subprocess,re; sys.path.insert(0,'src'); import stimuli, msa
from concurrent.futures import ThreadPoolExecutor
d=stimuli.by_id()
sids=['explicit/tug-of-war_effort_team-explain-away-11-dec_win_how_much_explicit_continuous_variable','novel/biathalon_shooting-accuracy_team-confounded-opponent-11-dec_win_how_much_novel_continuous_variable','implicit/biathalon_shooting-accuracy_team-confounded-opponent-12-dec_win_how_much_implicit_continuous_variable']
def call(args):
    prompt, mode, model = args
    cmd=["claude","-p","--model",model,"--tools","","--output-format","json","--no-session-persistence","--strict-mcp-config","--setting-sources",""]
    if mode=='append': cmd+=["--append-system-prompt",msa.SYSTEM]
    if mode=='inline': prompt = msa.SYSTEM+"\n\n"+prompt
    o=subprocess.run(cmd,input=prompt,capture_output=True,text=True,cwd='tmp')
    j=json.loads(o.stdout); return j.get('stop_reason'), j.get('usage',{}).get('output_tokens')
V={}
for sid in sids:
    sc=d[sid]; p=msa.get_parse(sc); full=msa.program_prompt(sc,p,0)
    for mode in ['inline','append']:
        for model in ['sonnet','opus']:
            V[(sid.split('_team-')[1][:25], sid.split('/')[0], mode, model)]=(full,mode,model)
with ThreadPoolExecutor(12) as e_:
    for k,r in zip(V, e_.map(call, V.values())): print(k, r)
