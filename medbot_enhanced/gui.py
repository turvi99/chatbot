# -*- coding: utf-8 -*-
"""MedBot v2.0 - Enhanced Healthcare Chatbot GUI"""

from tkinter import *
import tkinter.messagebox
import tkinter.filedialog
import time

EMERGENCY_KEYWORDS = [
    "chest pain", "heart attack", "can't breathe", "cannot breathe",
    "unconscious", "not breathing", "stroke", "severe pain",
    "emergency", "call ambulance", "dying", "help me now"
]

try:
    import nltk, random, numpy as np, json, pickle
    from nltk.stem import WordNetLemmatizer
    from tensorflow.keras.models import load_model

    lemmatizer = WordNetLemmatizer()
    with open('intents.json') as f:
        intents = json.load(f)
    words   = pickle.load(open('words.pkl','rb'))
    classes = pickle.load(open('classes.pkl','rb'))
    model   = load_model('chatbotmodel.h5')

    def clean_up_sentence(sentence):
        w = nltk.word_tokenize(sentence)
        return [lemmatizer.lemmatize(x) for x in w]

    def bag_of_words(sentence):
        sw = clean_up_sentence(sentence)
        bag = [0]*len(words)
        for w in sw:
            for i,word in enumerate(words):
                if word==w: bag[i]=1
        return np.array(bag)

    def predict_class(sentence):
        bow = bag_of_words(sentence)
        res = model.predict(np.array([bow]))[0]
        results = [[i,r] for i,r in enumerate(res) if r>0.25]
        results.sort(key=lambda x:x[1],reverse=True)
        return [{'intent':classes[r[0]],'probability':str(r[1])} for r in results]

    def get_response(intents_list,intents_json):
        tag = intents_list[0]['intent']
        for i in intents_json['intents']:
            if i['tag']==tag:
                return random.choice(i['responses'])
        return "I'm not sure about that. Please consult a doctor."

    def chat(message):
        ints = predict_class(message)
        return get_response(ints, intents)

    MODEL_LOADED = True
except Exception:
    MODEL_LOADED = False
    def chat(message):
        return "Model not loaded. Please run training_py.py first to generate chatbotmodel.h5."


class BMICalculator(Toplevel):
    def __init__(self, parent):
        super().__init__(parent)
        self.title("BMI Calculator")
        self.geometry("320x260")
        self.resizable(False,False)
        self.configure(bg="#EEEEEE")
        Label(self,text="BMI Calculator",font="Verdana 12 bold",bg="#EEEEEE").pack(pady=10)
        frame=Frame(self,bg="#EEEEEE"); frame.pack(pady=5)
        Label(frame,text="Weight (kg):",bg="#EEEEEE",font="Verdana 10").grid(row=0,column=0,sticky=W,padx=10,pady=5)
        self.weight=Entry(frame,width=10,font="Verdana 10"); self.weight.grid(row=0,column=1,padx=10)
        Label(frame,text="Height (cm):",bg="#EEEEEE",font="Verdana 10").grid(row=1,column=0,sticky=W,padx=10,pady=5)
        self.height=Entry(frame,width=10,font="Verdana 10"); self.height.grid(row=1,column=1,padx=10)
        Button(self,text="Calculate BMI",font="Verdana 10",bg="#4CAF50",fg="white",
               command=self.calculate,relief=GROOVE,padx=10,pady=5).pack(pady=10)
        self.result=Label(self,text="",font="Verdana 10 bold",bg="#EEEEEE",wraplength=280)
        self.result.pack(pady=5)

    def calculate(self):
        try:
            w=float(self.weight.get()); h=float(self.height.get())/100
            bmi=w/(h**2)
            if bmi<18.5: cat,col="Underweight","#2196F3"
            elif bmi<25: cat,col="Normal weight","#4CAF50"
            elif bmi<30: cat,col="Overweight","#FF9800"
            else: cat,col="Obese","#F44336"
            self.result.config(text=f"BMI: {bmi:.2f}\nCategory: {cat}",fg=col)
        except ValueError:
            self.result.config(text="Please enter valid numbers.",fg="red")


class ChatInterface(Frame):
    def __init__(self,master=None):
        Frame.__init__(self,master)
        self.master=master
        self.tl_bg="#EEEEEE"; self.tl_bg2="#EEEEEE"; self.tl_fg="#000000"
        self.font="Verdana 10"

        menu=Menu(self.master); self.master.config(menu=menu,bd=5)

        file=Menu(menu,tearoff=0); menu.add_cascade(label="File",menu=file)
        file.add_command(label="Save Chat Log",command=self.save_chat)
        file.add_command(label="Clear Chat",command=self.clear_chat)
        file.add_separator()
        file.add_command(label="Exit",command=self.chatexit)

        options=Menu(menu,tearoff=0); menu.add_cascade(label="Options",menu=options)
        font_menu=Menu(options,tearoff=0); options.add_cascade(label="Font",menu=font_menu)
        font_menu.add_command(label="Default",command=self.font_change_default)
        font_menu.add_command(label="Times",command=self.font_change_times)
        font_menu.add_command(label="System",command=self.font_change_system)
        font_menu.add_command(label="Helvetica",command=self.font_change_helvetica)
        font_menu.add_command(label="Fixedsys",command=self.font_change_fixedsys)

        color_theme=Menu(options,tearoff=0); options.add_cascade(label="Color Theme",menu=color_theme)
        color_theme.add_command(label="Default",command=self.color_theme_default)
        color_theme.add_command(label="Grey",command=self.color_theme_grey)
        color_theme.add_command(label="Blue",command=self.color_theme_dark_blue)
        color_theme.add_command(label="Torque",command=self.color_theme_turquoise)
        color_theme.add_command(label="Hacker",command=self.color_theme_hacker)

        tools=Menu(menu,tearoff=0); menu.add_cascade(label="Tools",menu=tools)
        tools.add_command(label="BMI Calculator",command=self.open_bmi)
        tools.add_command(label="Emergency Contacts",command=self.emergency_contacts)

        help_option=Menu(menu,tearoff=0); menu.add_cascade(label="Help",menu=help_option)
        help_option.add_command(label="About MedBot",command=self.msg)
        help_option.add_command(label="Developers",command=self.about)

        self.text_frame=Frame(self.master,bd=6); self.text_frame.pack(expand=True,fill=BOTH)
        self.text_box_scrollbar=Scrollbar(self.text_frame,bd=0); self.text_box_scrollbar.pack(fill=Y,side=RIGHT)
        self.text_box=Text(self.text_frame,yscrollcommand=self.text_box_scrollbar.set,state=DISABLED,
                           bd=1,padx=6,pady=6,spacing3=8,wrap=WORD,bg=None,font="Verdana 10",
                           relief=GROOVE,width=10,height=1)
        self.text_box.pack(expand=True,fill=BOTH)
        self.text_box_scrollbar.config(command=self.text_box.yview)

        self.entry_frame=Frame(self.master,bd=1); self.entry_frame.pack(side=LEFT,fill=BOTH,expand=True)
        self.entry_field=Entry(self.entry_frame,bd=1,justify=LEFT)
        self.entry_field.pack(fill=X,padx=6,pady=6,ipady=3)

        self.send_button_frame=Frame(self.master,bd=0); self.send_button_frame.pack(fill=BOTH)
        self.send_button=Button(self.send_button_frame,text="Send",width=5,relief=GROOVE,bg='white',bd=1,
                                command=lambda:self.send_message_insert(None),
                                activebackground="#FFFFFF",activeforeground="#000000")
        self.send_button.pack(side=LEFT,ipady=8,expand=True)
        self.master.bind("<Return>",self.send_message_insert)
        self.last_sent_label(date="No messages sent.")
        self._bot_msg("Welcome to MedBot v2.0!\nDiseases covered: Common Cold, Fever, Diabetes, "
                      "Depression, Asthma, COVID-19, Hypertension, Malaria, Heart Disease.\n"
                      "Type your symptoms or type 'emergency' for urgent help numbers.\n")

    def _bot_msg(self,msg):
        self.text_box.configure(state=NORMAL)
        self.text_box.insert(END,"MedBot : "+msg+"\n\n")
        self.text_box.configure(state=DISABLED)
        self.text_box.see(END)

    def send_message_insert(self,event):
        user_input=self.entry_field.get().strip()
        if not user_input: return
        self.text_box.configure(state=NORMAL)
        self.text_box.insert(END,"You : "+user_input+"\n")
        self.text_box.configure(state=DISABLED)
        self.text_box.see(END)
        if any(kw in user_input.lower() for kw in EMERGENCY_KEYWORDS):
            tkinter.messagebox.showwarning("EMERGENCY ALERT",
                "Your message contains emergency-related keywords!\n\n"
                "If this is a medical emergency, please call:\n"
                "  India:  108 (Ambulance)\n  USA:    911\n  UK:     999\n\n"
                "Do NOT wait. Seek immediate medical attention.")
        response=chat(user_input)
        self._bot_msg(response)
        self.last_sent_label(str(time.strftime("Last message sent: %B %d, %Y at %I:%M %p")))
        self.entry_field.delete(0,END)

    def save_chat(self):
        fp=tkinter.filedialog.asksaveasfilename(
            defaultextension=".txt",
            filetypes=[("Text files","*.txt"),("All files","*.*")],
            initialfile="MedBot_chat_log.txt",title="Save Chat Log")
        if fp:
            content=self.text_box.get("1.0",END)
            with open(fp,"w",encoding="utf-8") as f:
                f.write("=== MedBot v2.0 Chat Log ===\n")
                f.write(f"Saved on: {time.strftime('%B %d, %Y at %I:%M %p')}\n")
                f.write("="*40+"\n\n"+content)
            tkinter.messagebox.showinfo("Saved",f"Chat log saved to:\n{fp}")

    def open_bmi(self): BMICalculator(self.master)

    def emergency_contacts(self):
        tkinter.messagebox.showinfo("Emergency Contacts",
            "INDIA:\n  Ambulance: 108\n  Medical Helpline: 102\n  Police: 100\n\n"
            "USA:\n  Emergency: 911\n\nUK:\n  Emergency: 999\n\n"
            "Online Consultation:\n  1mg: https://www.1mg.com/\n  DocsApp: https://www.docsapp.in/")

    def last_sent_label(self,date):
        try: self.sent_label.destroy()
        except AttributeError: pass
        self.sent_label=Label(self.entry_frame,font="Verdana 7",text=date,bg=self.tl_bg2,fg=self.tl_fg)
        self.sent_label.pack(side=LEFT,fill=BOTH,padx=3)

    def clear_chat(self):
        self.text_box.config(state=NORMAL)
        self.last_sent_label(date="No messages sent.")
        self.text_box.delete(1.0,END)
        self.text_box.config(state=DISABLED)
        self._bot_msg("Chat cleared. How can I help you?")

    def chatexit(self): exit()

    def msg(self):
        tkinter.messagebox.showinfo("MedBot v2.0",
            "MedBot is an AI-powered healthcare chatbot.\n"
            "Built with: Python, NLTK, TensorFlow/Keras, Tkinter\n"
            "Diseases: Common Cold, Fever, Diabetes, Depression,\n"
            "  Asthma, COVID-19, Hypertension, Malaria, Heart Disease\n\n"
            "NOTE: MedBot is NOT a substitute for professional medical advice.")

    def about(self):
        tkinter.messagebox.showinfo("MedBot Developers",
            "1. Samarth Kumar Pal\n2. Rakesh Kumar\n3. Amber Kakkar\n4. Akash Upadhyay\n\nMedBot v2.0")

    def font_change_default(self):
        self.text_box.config(font="Verdana 10"); self.entry_field.config(font="Verdana 10")
    def font_change_times(self):
        self.text_box.config(font="Times 11"); self.entry_field.config(font="Times 11")
    def font_change_system(self):
        self.text_box.config(font="System"); self.entry_field.config(font="System")
    def font_change_helvetica(self):
        self.text_box.config(font="Helvetica 10"); self.entry_field.config(font="Helvetica 10")
    def font_change_fixedsys(self):
        self.text_box.config(font="Fixedsys"); self.entry_field.config(font="Fixedsys")

    def _apply_theme(self,bg,bg2,fg):
        self.master.config(bg=bg); self.text_frame.config(bg=bg); self.entry_frame.config(bg=bg)
        self.text_box.config(bg=bg2,fg=fg); self.entry_field.config(bg=bg2,fg=fg,insertbackground=fg)
        self.send_button_frame.config(bg=bg); self.send_button.config(bg=bg2,fg=fg)
        self.sent_label.config(bg=bg,fg=fg)
        self.tl_bg=bg2; self.tl_bg2=bg; self.tl_fg=fg

    def color_theme_default(self):     self._apply_theme("#EEEEEE","#FFFFFF","#000000")
    def color_theme_grey(self):        self._apply_theme("#444444","#4f4f4f","#ffffff")
    def color_theme_dark_blue(self):   self._apply_theme("#263b54","#1c2e44","#FFFFFF")
    def color_theme_turquoise(self):   self._apply_theme("#003333","#669999","#FFFFFF")
    def color_theme_hacker(self):      self._apply_theme("#0F0F0F","#0F0F0F","#33FF33")


if __name__=="__main__":
    root=Tk()
    ChatInterface(root)
    root.geometry("550x550")
    root.title("MedBot v2.0 - Healthcare Chatbot")
    root.mainloop()
