import sys,json,subprocess; sys.path.insert(0,'src'); import stimuli, msa
sc=stimuli.by_id()['explicit/tug-of-war_effort_team-explain-away-11-dec_win_how_much_explicit_continuous_variable']
p=msa.get_parse(sc); full=msa.program_prompt(sc,p,0)
ex=msa._examples(sc)
def call(prompt, system=msa.SYSTEM):
    o=subprocess.run(["claude","-p","--model","sonnet","--tools","","--output-format","json","--no-session-persistence","--strict-mcp-config","--setting-sources","","--system-prompt",system],input=prompt,capture_output=True,text=True,cwd='tmp')
    return json.loads(o.stdout).get('stop_reason')
noex=full
for e in ex: noex=noex.replace(e,'')
print('no examples:', call(noex))
for i,e in enumerate(ex): print('example',i,e[:60].replace('\n',' '), call(e+"\n\nSummarize the above in one sentence."))
print('no system:', call(full, system="You are a helpful assistant."))
