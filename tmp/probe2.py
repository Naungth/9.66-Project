import sys,json,subprocess; sys.path.insert(0,'src'); import stimuli, msa
sc=stimuli.by_id()['explicit/tug-of-war_effort_team-explain-away-11-dec_win_how_much_explicit_continuous_variable']
p=msa.get_parse(sc); full=msa.program_prompt(sc,p,0)
ex=msa._examples(sc)
def call(prompt, model="sonnet"):
    o=subprocess.run(["claude","-p","--model",model,"--tools","","--output-format","json","--no-session-persistence","--strict-mcp-config","--setting-sources","","--system-prompt",msa.SYSTEM],input=prompt,capture_output=True,text=True,cwd='tmp')
    j=json.loads(o.stdout); return j.get('stop_reason'), j.get('usage',{}).get('output_tokens')
def drop(n):
    s=full
    for e in ex[n:]: s=s.replace(e,'')
    return s
for n in [1,2,3]: print('keep',n,'examples:', call(drop(n)))
print('opus full:', call(full,'opus'))
print('haiku full:', call(full,'haiku'))
