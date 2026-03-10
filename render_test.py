from jinja2 import Environment, FileSystemLoader

env = Environment(loader=FileSystemLoader('templates'))
t = env.get_template('market.html')
print('template loaded successfully')
print(t.render(result={'total_jobs':10,'avg_salary':5,'matched_skills':['A','B'],'missing_skills':['C'],'skill_gap_percent':50}))
