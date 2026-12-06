from sentence_transformers import SentenceTransformer, util

model = SentenceTransformer("all-MiniLM-L6-v2")
"""notes = [
    "How to reset my router",
    "Best biryani in Hyderabad",
    "Fixing slow WiFi at home",
]"""
notes = [
    "How to reset my router",
    "Best biryani in Hyderabad",
    "Fixing slow WiFi at home",
    "Restart the modem when the connection is unstable",
    "Paneer butter masala recipe",
    "Python list comprehension examples",
    "Interview tips for AI engineer roles",
    "Docker container keeps restarting",
    "Weekend trek near Pune",
    "Router firmware update steps",
    "Best street food in Chennai",
    "How RAG retrieves documents",
    "Monthly budget for groceries",
]
# query = "my internet keeps dropping"
# query = "preparing for a job interview"
# query = "something spicy to eat"
query = "hyderabad"

scores = util.cos_sim(model.encode(query), model.encode(notes))[0]
for note, score in sorted(zip(notes, scores), key=lambda x: -x[1])[:3]:
    print(f"{score:.2f} {note}")

    print(len(model.encode("hello")))
