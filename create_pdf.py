from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import letter

def make_pdf(path = "D:\\PDF_chat_bot\\knowledge_base.pdf"):
    c = canvas.Canvas(path, pagesize = letter)
    text = c.beginText(40, 750)
    lines = [
        "Insuarance agency customer care knowledge base",
        "Q: How do I file a claim?",
        "A: To file a claim, you can contact our customer service department at 1-800-123-4567 or visit our website and fill out the claim form online.",
        "Q: What documents do I need to file a claim?",
        "A: To file a claim, you will need to provide the following documents: claim form, police report (if applicable), photos of the damage, and any other relevant documents.",
        "Q: How long does it take to process a claim?",
        "A: The time it takes to process a claim varies depending on the complexity of the claim. However, most claims are processed within 2-3 weeks.",
        "Q: What is the difference between a deductible and a premium?",
        "A: A deductible is the amount of money you pay out of pocket for a claim, while a premium is the amount of money you pay for insurance coverage.",
        "Q: What is the difference between a deductible and a premium?",
        "A: A deductible is the amount of money you pay out of pocket for a claim, while a premium is the amount of money you pay for insurance coverage.",
    ]
    
    for line in lines:
        text.textLine(line)
    c.drawText(text)
    c.save()

make_pdf()