from base import data, encoder, save
from linear_adapter import retrieve

if __name__=="__main__":
    docs, questions, info = data()
    st = {}
    rankings = retrieve(docs, [q["question"] for q in questions], encoder(), 5, "upstream", stats=st)
    assert len(rankings)==len(questions)
    save("linear",rankings,info,st)
