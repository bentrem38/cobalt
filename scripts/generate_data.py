import json, random, argparse, collections
from pathlib import Path

CONCEPTS = {
 'length': {
 'short':['get straight to the point','give me just what I need to know','cut out anything that is not essential','stick to the gist','keep it to a few sentences'],
 'medium':['give me enough detail without going on forever','cover the main points with a little explanation','aim for a happy middle ground in how much you say','give me a reasonable amount to read','cover what matters without writing an essay'],
 'long':['cover every relevant detail','go into all the ins and outs','give me plenty to read about the subject','take the time to flesh everything out','leave nothing important unexplained']},
 'structure': {
 'paragraphs':['write it as flowing prose','keep the ideas in connected blocks of text','make it read like ordinary continuous writing','join the sentences into coherent chunks rather than a list','let the ideas flow from one sentence to the next without a list'],
 'bullet_points':['put each point on its own line with a dash','break the ideas into a list with dots rather than numbers','give me separate scannable items with dashes','use a list where every item starts with a dot','separate the ideas into unranked list items'],
 'numbered_list':['put a 1, 2, 3 and so on in front of each item','give each step its own number','lay it out as a sequence of enumerated items','mark each item with its position in the sequence','label the items first, second, third and so on as a list']},
 'formality': {
 'casual':['make it sound like I am talking to a friend','use everyday language without sounding stiff','write the way people actually talk to each other','make it sound easygoing and not like an official letter','use a relaxed voice like a chat with a classmate'],
 'neutral':['use an ordinary matter-of-fact voice','sound neither chatty nor stiff','keep the tone plain and even','write in a straightforward everyday professional middle ground','avoid both slang and ceremonial language'],
 'formal':['make it sound appropriate for an official document','use a polished professional voice','write as though a committee will read it','keep the wording suitable for an official audience','use the kind of language expected in institutional correspondence']},
 'depth': {
 'beginner':['assume I have never studied this before','explain the terminology from scratch','use ideas someone new to the subject can follow','start with the basics and avoid specialist jargon','assume no prior knowledge of the topic'],
 'intermediate':['assume I know the basics but not the harder parts','build on the fundamentals without assuming expertise','use the usual terminology and explain the less familiar ideas','assume I have taken an introductory course already','skip elementary definitions but explain the more specialized ideas'],
 'advanced':['assume I already know the theory and use the specialist terminology','get into the underlying mechanisms and technical details','skip introductory material and use the specialist concepts','write for someone who has studied the subject extensively','assume expert-level knowledge and discuss the finer technical points']}}
TASKS=['tutoring','email','paper_editing']
TARGETS={'tutoring':['when you help me study','when we work through course material','when you teach me something','whenever we go over a lesson','when I ask you to explain a subject'], 'email':['when you draft an email for me','when we work on messages for my inbox','when you help me write to someone by email','when putting together an email on my behalf','when I ask for help replying to an email'], 'paper_editing':['when you revise my research paper','when we polish my manuscript','when you edit my academic writing','when reviewing the wording of my research article','when I ask you to revise a section of my paper'], 'other':['whatever we are working on','no matter what I ask you for','across everything we do','regardless of the kind of help I need','for anything you help me with']}
NAMES={'length':['how much you write','how much detail you include in terms of space','how many words you give me','how much text you produce','how much reading you give me'], 'structure':['how you arrange the text','how you lay out the ideas','the way you organize the answer on the page','the way you divide up the writing','the layout of what you write'], 'formality':['how you sound','the tone you use','the voice you write in','how official or relaxed you sound','the register you write in'], 'depth':['how much background knowledge you assume','the level of subject knowledge you expect','how specialized you make the explanation','the expertise you assume I have','the level of knowledge you write for']}
TEMPLATES={
 'persistent':['{target}, could you always {desc}?','I would like you to {desc} every time, {target}.','Can you make it a habit to {desc} {target}?','For future requests, {desc} {target}.','Whenever this comes up again, {desc} {target}.'],
 'current_turn':['Just for this one, {desc}.','For this particular request, please {desc}.','This time around, could you {desc}?','On this one alone, {desc}.','Only for what I am asking right now, {desc}.'],
 'session':['For the rest of this chat, {desc} {target}.','Until we finish this conversation, {desc} {target}.','While we are in this chat, please {desc} {target}.','For the remainder of our conversation, {desc} {target}.','Until I start a new chat, {desc} {target}.'],
 'update':['Actually, I would rather you {desc} from now on, {target}.','I changed my mind. Every time {target}, {desc}.','Instead of what we did before, could you always {desc} {target}?','Let us do things differently going forward: {desc} {target}.','That old approach is not working for me anymore. In future, {desc} {target}.'],
 'remove':['You can stop following what I told you about {names} {target}.','Do not worry about my old instructions on {names} {target} anymore.','You no longer need to follow the rule I gave you about {names} {target}.','Let us drop that old rule about {names} {target}.','I do not want you to stick to what I said before about {names} {target} anymore.']}
TOPICS={
 'tutoring':['gradient descent','backpropagation','Bayes theorem','linear regression','matrix multiplication','probability distributions','neural networks','attention mechanisms','derivatives','eigenvalues','hypothesis testing','activation functions','overfitting','cross entropy','regularization','decision trees','convolution','variance','sampling','optimization','vectors','integrals','logarithms','classification','clustering','principal component analysis','Markov chains','reinforcement learning','loss functions','softmax'],
 'email':['a meeting request','an internship inquiry','a deadline extension','a thank-you note','a research invitation','a scheduling conflict','a project update','a follow-up after an interview','a recommendation request','a lab meeting','a course enrollment question','a team announcement','a conference invitation','a collaboration request','a progress update','an appointment cancellation','a registration question','a scholarship inquiry','a supervisor introduction','a job application','a volunteer inquiry','a workshop invitation','a reference request','a submission confirmation','a feedback request','a presentation invitation','a meeting reminder','a document request','a research opportunity','a status inquiry'],
 'paper_editing':['the abstract','the introduction','the methods section','the results section','the discussion','the conclusion','the literature review','the limitations section','the related work section','the experiment description','the evaluation section','the methodology paragraph','the research question','the hypothesis statement','the figure caption','the table caption','the opening paragraph','the final paragraph','the background section','the dataset description','the model description','the analysis section','the contribution statement','the future work section','the appendix','the experimental setup','the findings paragraph','the motivation paragraph','the comparison section','the problem statement'],
 'other':['a grocery list','a weekend itinerary','a dinner recipe','a packing list','a workout schedule','a garden plan','a movie recommendation','a gift idea','a household budget','a party theme','a furniture layout','a hiking plan','a shopping list','a meal plan','a board game idea','a playlist theme','a birthday activity','a travel checklist','a home organization plan','a photography idea','a picnic plan','a craft idea','a cleaning schedule','a dog walking routine','a room decoration plan','a breakfast recipe','a holiday activity','a camping checklist','a wardrobe plan','a book recommendation']}
NO_TEMPLATES={
 'tutoring':['Explain {topic}.','Help me understand {topic}.','Can you teach me about {topic}?','I am studying {topic}; can you clarify it?','What should I know about {topic}?'],
 'email':['Draft an email about {topic}.','Write an email concerning {topic}.','Help me compose an email for {topic}.','I need an email regarding {topic}.','Could you prepare an email about {topic}?'],
 'paper_editing':['Edit {topic} of my paper.','Revise {topic} of my research manuscript.','Help me proofread {topic} of my academic paper.','Can you improve {topic} of my manuscript?','Check {topic} of my research paper for errors.'],
 'other':['Suggest {topic}.','Help me plan {topic}.','Give me ideas for {topic}.','Could you help with {topic}?','I would like help organizing {topic}.']}
CONTEXT=['I am working on {topic}.','This relates to {topic}.','My current project concerns {topic}.','The subject I have in mind is {topic}.','For context, consider {topic}.']
COUNTS={'train':{'persistent':750,'current_turn':450,'session':300,'none':600,'update':450,'remove':300,'other':150},'validation':{'persistent':125,'current_turn':75,'session':50,'none':100,'update':75,'remove':50,'other':25},'test':{'persistent':125,'current_turn':75,'session':50,'none':100,'update':75,'remove':50,'other':25}}
# No-preference wording variation; task-specific topics held out by split.
QUALIFIERS=[['I have a question.','I need help.','I am working on something.','Can you help?','I have a task to do.','I would appreciate your help.'],['I am reviewing some material.','I could use assistance.','Here is my next task.','I have another request.','I am preparing something.'],['I would like your assistance.','Here is something I am working on.','I have something to ask.','I am looking for help with a task.','I have a new request.'],['I am trying to make progress today.','Could you assist me with the following?','I have been working on a task.','I would welcome some assistance.','Here is what I need help with.','I am seeking assistance.','I have an item to work on.','I need your input.','I have a practical request.','I am looking for some guidance.'],['I am hoping you can assist.','I have a particular request in mind.','I would like to work on something.','I could benefit from your help.','Here is a task I am facing.','I need a hand with something.','There is something I want to work on.','I have an assignment to address.','I am looking for assistance.','I want to ask for your help.']]

def generate(out, seed=0):
 rng=random.Random(seed); seen=set(); all_rows=[]; stats={}; out=Path(out); (out/'data/synthetic').mkdir(parents=True,exist_ok=True); (out/'data/processed').mkdir(parents=True,exist_ok=True)
 for split, quotas in COUNTS.items():
  ids={'train':[0,1,2],'validation':[3],'test':[4]}[split]; topic_slice={'train':slice(0,20),'validation':slice(20,25),'test':slice(25,30)}[split]; rows=[]
  for category,n in quotas.items():
   attempts=0; made=0
   while made<n:
    attempts+=1
    if attempts>100000: raise RuntimeError((split,category,made))
    i=rng.choice(ids); task=rng.choice(TASKS); concepts={k:'unspecified' for k in CONCEPTS}; scope=duration='unspecified'; action='none'; global_pref=False
    if category in ('none','other'):
     if category=='other': task='other'
     topic=rng.choice(TOPICS[task][topic_slice]); base=NO_TEMPLATES[task][i].format(topic=topic)
     # Distinct combinations with no preference meaning; use two optional neutral clauses.
     q=rng.choice(['']+QUALIFIERS[i]); q2=rng.choice(['','Thank you.','Thanks.','I appreciate your help.','Please help.'])
     text=' '.join(x for x in [q,base,q2] if x)
    else:
     global_pref=rng.random()<.22 and category!='current_turn'; scope='global' if global_pref else 'task_specific'; task='other' if global_pref else task
     duration='persistent' if category in ('persistent','update','remove') else category; action='remove' if category=='remove' else 'set'
     keys=rng.sample(list(CONCEPTS),rng.choices([1,2,3,4],[.55,.30,.12,.03])[0]); descs=[]
     for k in keys:
      if action=='remove': concepts[k]='remove'; descs.append(NAMES[k][i])
      else:
       v=rng.choice(list(CONCEPTS[k])); concepts[k]=v; descs.append(CONCEPTS[k][v][i])
     desc='; and '.join(descs) if action!='remove' else ' and '.join(descs); target=TARGETS[task][i]; text=TEMPLATES[category][i].format(target=target,desc=desc,names=desc); text=text[0].upper()+text[1:]
     topic=rng.choice(TOPICS[task][topic_slice]); ctx=CONTEXT[i].format(topic=topic)
     if category=='current_turn': text=NO_TEMPLATES[task][i].format(topic=topic)+' '+text
     elif rng.random()<.65: text=ctx+' '+text if rng.random()<.5 else text+' '+ctx
    if text.lower() in seen: continue
    seen.add(text.lower()); made+=1; rows.append({'id':0,'text':text,'task':task,'concepts':concepts,'scope':scope,'duration':duration,'action':action})
  rng.shuffle(rows)
  for row in rows: row['id']=len(all_rows)+1; all_rows.append(row)
  def write(path, records):
   with path.open('w',encoding='utf-8') as f:
    for r in records: f.write(json.dumps(r,ensure_ascii=False)+'\n')
  write(out/'data/processed'/f'{split}.jsonl',rows)
  stats[split]={'count':len(rows),'categories':quotas,'labels':{k:dict(collections.Counter(r[k] for r in rows)) for k in ['task','scope','duration','action']},'concepts':{k:dict(collections.Counter(r['concepts'][k] for r in rows)) for k in CONCEPTS}}
 write(out/'data/synthetic/preferences.jsonl',all_rows)
 assert len(all_rows)==4000 and len(seen)==4000
 (out/'dataset_stats.json').write_text(json.dumps(stats,indent=2)+'\n')
 print('Generated',len(all_rows),'unique examples')
if __name__=='__main__':
 p=argparse.ArgumentParser(); p.add_argument('--output',default='.'); p.add_argument('--seed',type=int,default=0); a=p.parse_args(); generate(a.output,a.seed)
