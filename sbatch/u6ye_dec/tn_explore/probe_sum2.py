import json, sys, collections, statistics as st
R=[json.loads(l.split("] ",1)[1]) for l in open(sys.argv[1], errors="ignore") if l.startswith("[PROBE] {")]
g=collections.defaultdict(list)
for r in R: g[(r.get("probe_t"), r.get("depth"), "BACK" if (r.get("cmd") or [0])[0] < 0 else "FWD")].append(r)
def m(rs,k):
    v=[r[k] for r in rs if isinstance(r.get(k),(int,float))]; return st.mean(v) if v else float("nan")
print("records", len(R))
print("  t depth cmd  n | student | teacher  t.flip  t.resp | fake   f.flip  f.resp | |fake-teach| |fake-stud| |teach-stud| | dmd_push critic_push")
for k in sorted(g, key=lambda x:(x[0] or 0, x[1] or 0, x[2])):
    rs=g[k]
    print("%4s %4s %4s %2d | %+.3f | %+.3f %+.3f %+.3f | %+.3f %+.3f %+.3f | %.4f %.4f %.4f | %+.4f %+.4f" % (k[0],k[1],k[2],len(rs), m(rs,"div_raw"),
      m(rs,"div_teacher"),m(rs,"div_teacher_flip"),m(rs,"div_teacher")-m(rs,"div_teacher_flip"),
      m(rs,"div_fake"),m(rs,"div_fake_flip"),m(rs,"div_fake")-m(rs,"div_fake_flip"),
      m(rs,"x0_fake_minus_teacher"),m(rs,"x0_fake_minus_student"),m(rs,"x0_teacher_minus_student"), m(rs,"dmd_ddiv"), m(rs,"action_ddiv")))
