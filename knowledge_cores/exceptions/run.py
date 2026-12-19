"""Isolated one-item calls through the claude CLI: no tools, plugins, settings or CLAUDE.md. usage: run.py pilot|main [model ...]"""
import json, time, os, re, subprocess, sys, tempfile, pathlib
from concurrent.futures import ThreadPoolExecutor
H=pathlib.Path(__file__).resolve().parent; SET=sys.argv[1]
DEF="""Тебе дают правило и возражение. Возражение всегда правдиво. Реши, что оно делает с правилом.
И – исключение. Правило говорит о том, как бывает обычно. Случай подпадает под правило, но нарушает его. Правило остаётся.
К – контрпример. Правило обещает, что так будет в каждом случае. Случай подпадает под правило и нарушает его. В таком виде правило неверно.
Г – граница. Случай не подпадает под условия правила. Противоречия нет.
Силу правила читай буквально. Если в правиле есть слова, которые обещают каждый случай («все», «любой», «каждый», «всегда», «никогда», «невозможно», «не существует», «без исключений»), правило обещает каждый случай, в какой бы области оно ни было. Если таких слов нет, силу задаёт вид знания: утверждение математики или логики обещает каждый случай; закономерность языка, природы или быта, норма или порядок, совет или прикидка говорят о том, как бывает обычно.
"""
END="\nПоследняя строка ответа должна быть ровно такой: ОТВЕТ: X, где X – одна из букв И, К, Г."
C={"direct":DEF+"Не рассуждай. Напиши только одну строку: ОТВЕТ: X, где X – одна из букв И, К, Г.",
 "reason":DEF+"Сначала напиши короткий разбор: свободно, в нескольких предложениях разбери правило и возражение."+END,
 "markup":DEF+"""Сначала разметь правило, по одной строке на пункт:
СИЛА: «обычно» или «всегда» – что на самом деле обещает правило, даже если этих слов в нём нет.
УСЛОВИЯ: к каким случаям правило относится.
ПОДПАДАЕТ: да или нет – подпадает ли случай из возражения под эти условия."""+END}
MODELS=sys.argv[2:] or ["claude-haiku-5-5","claude-sonnet-5-5"]
items=[x for x in json.load(open(H/"items.json")) if x["set"]==SET]; out=H/f"answers_{SET}.jsonl"
done={(r["id"],r["cond"],r["model"]) for r in map(json.loads,open(out))} if out.exists() else set()
iso=tempfile.mkdtemp(); open(iso+"/mcp.json","w").write('{"mcpServers":{}}')
env={k:v for k,v in os.environ.items() if not k.startswith(("TELEGRAM","CLAUDECODE","CLAUDE_CODE"))}  # hidden thinking cannot be switched off from the CLI (MAX_THINKING_TOKENS, alwaysThinkingEnabled tried); its tokens are logged in "hidden"
def one(j):
    x,c,m=j; p=f"Правило: {x['rule']}\nВозражение: {x['objection']}"
    for _ in range(3):
        try:
            r=subprocess.run(["claude","-p","--model",m,"--system-prompt",C[c],"--tools","","--setting-sources","","--strict-mcp-config","--mcp-config",iso+"/mcp.json","--disable-slash-commands","--no-session-persistence","--output-format","json"],input=p,capture_output=True,text=True,cwd=iso,env=env,timeout=180)
            d=json.loads(r.stdout)
            if d.get("is_error"):
                print("ERR",m,c,x["id"],str(d.get("result"))[:200],flush=True); time.sleep(20); continue
            a=re.findall(r"ОТВЕТ:\W*([ИКГ])",d["result"])
            return dict(id=x["id"],triple=x["triple"],domain=x["domain"],mode=x["mode"],gold=x["gold"],cond=c,model=m,ans=a[-1] if a else None,text=d["result"],out_tokens=d["usage"]["output_tokens"],hidden=(d["usage"].get("output_tokens_details") or {}).get("thinking_tokens"))
        except Exception as e: print('EXC',m,c,x['id'],repr(e)[:200],flush=True); time.sleep(5)
    return None
J=[(x,c,m) for m in MODELS for c in C for x in items if (x["id"],c,m) not in done]; bad=0
with ThreadPoolExecutor(6) as ex, open(out,"a") as f:
    for r in ex.map(one,J):
        if r is None: bad+=1; continue
        f.write(json.dumps(r,ensure_ascii=False)+"\n"); f.flush()
print("done",len(J)-bad,"failed",bad)
