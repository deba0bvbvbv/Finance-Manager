from flask import Flask, render_template, request
from emi_calc import emi_calculator, predict_default_prob

app = Flask(__name__)

@app.route('/', methods=['GET', 'POST'])
def home():
    # Initialize variables to None so they don't cause errors on first load
    emi = None
    prediction = None
    probability = None

    if request.method == 'POST':
        try:
            # 1. Collect data from the form
            # Ensure the keys 'Age', 'Income', etc., match the 'name' attribute in your HTML
            customer_data = {
                "Age": int(request.form['Age']),
                "Income": float(request.form['Income']),
                "LoanAmount": float(request.form['LoanAmount']),
                "InterestRate": float(request.form['InterestRate']),
                "LoanTerm": int(request.form['LoanTerm']),
                "CreditScore": int(request.form['CreditScore'])
            }
            
            # 2. Calculate EMI using your imported function
            emi = emi_calculator(
                customer_data['LoanAmount'], 
                customer_data['InterestRate'], 
                customer_data['LoanTerm']
            )
            
            # 3. Predict Probability using your imported function
            prob_value = predict_default_prob(customer_data)
            
            # 4. Process values for the HTML template
            if isinstance(prob_value, float):
                probability = round(prob_value * 100, 2)
                # Convert probability to a binary prediction for the HTML {% if prediction == 1 %}
                # 0.5 is the standard threshold for Logistic Regression
                prediction = 1 if prob_value >= 0.5 else 0
            else:
                # Handle cases where the model might return an error string
                probability = "Error"
                prediction = 0

        except Exception as e:
            print(f"Error during prediction: {e}")
            # You could pass an error message to the template here if desired

    # 5. Return the template with the specific variable names the HTML expects
    return render_template('index.html', 
                           emi=emi, 
                           prediction=prediction, 
                           probability=probability)

if __name__ == '__main__':
    # Setting debug=True helps you see errors in the browser during development
    app.run(debug=True)