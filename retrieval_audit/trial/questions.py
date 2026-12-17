PREFIX=['For an internal briefing','For a museum guide','For a newsletter','For an archive note']
NAMES=[f'D{i}' for i in range(4)]+[f'T{i}' for i in range(12)]
def questions(bank):
    def query(i,q,y):
        return PREFIX[i%4]+', please answer this question: '+q,q,y
    for form in ('rephrase','personas'):
        for i,r in enumerate(bank['edits']):
            yield query(i,r[form],r['answer'])
    for i,(q,y) in enumerate(bank['loc_hidden']):
        yield query(i,q,y)
