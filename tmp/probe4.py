import sys,json,subprocess,re; sys.path.insert(0,'src'); import stimuli, msa
from concurrent.futures import ThreadPoolExecutor
sc=stimuli.by_id()['explicit/tug-of-war_effort_team-explain-away-11-dec_win_how_much_explicit_continuous_variable']
ex=msa._examples(sc)
def call(args):
    prompt, system = args
    cmd=["claude","-p","--model","sonnet","--tools","","--output-format","json","--no-session-persistence","--strict-mcp-config","--setting-sources",""]
    if system: cmd+=["--system-prompt",system]
    o=subprocess.run(cmd,input=prompt,capture_output=True,text=True,cwd='tmp')
    return json.loads(o.stdout).get('stop_reason')
scen_only = lambda e: e.split('<END_SCENARIO>')[0]+'<END_SCENARIO>'
V = {
 'ex0+scenario, sys': (ex[0]+"\n\n"+sc.text+"\n\nWrite a WebPPL model for the last scenario.", msa.SYSTEM),
 'ex0+scenario, nosys': (ex[0]+"\n\n"+sc.text+"\n\nWrite a WebPPL model for the last scenario.", ""),
 'ex0 summarize, sys': (ex[0]+"\n\nSummarize the above in one sentence.", msa.SYSTEM),
 'ex0 summarize, nosys': (ex[0]+"\n\nSummarize the above in one sentence.", ""),
 'ex0-scen-only + scenario': (scen_only(ex[0])+"\n\n"+sc.text+"\n\nWrite a WebPPL model for the last scenario.", ""),
 'ex0 model-only + scenario': ("<START_WEBPPL_MODEL>"+ex[0].split('<START_WEBPPL_MODEL>')[1]+"\n\n"+sc.text+"\n\nWrite a WebPPL model for the scenario above.", ""),
 'ex3(exam) + scenario': (ex[3]+"\n\n"+sc.text+"\n\nWrite a WebPPL model for the last scenario.", ""),
 'scenario only': (sc.text+"\n\nWrite a WebPPL model for the scenario above.", ""),
}
with ThreadPoolExecutor(8) as e_:
    for k,r in zip(V, e_.map(call, V.values())): print(k, r)
