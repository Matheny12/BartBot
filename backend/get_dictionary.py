import urllib.request
import json

print("Downloading the dictionary... (This might take a second)")
url = "https://raw.githubusercontent.com/adambom/dictionary/master/dictionary.json"

try:
    # Download the open-source dictionary
    response = urllib.request.urlopen(url)
    data = json.loads(response.read().decode('utf-8'))

    print(f"Downloaded {len(data)} unique words!")
    print("Formatting into a clean text file...")

    # Write it completely clean, stripping out all computer code/JSON
    with open("clean_dictionary.txt", "w", encoding="utf-8") as f:
        for word, definition in data.items():
            # Format: "Word: Definition" with a double space between entries
            f.write(f"{word.capitalize()}: {definition}\n\n")

    print("Success! 'clean_dictionary.txt' is built and ready to train.")

except Exception as e:
    print(f"An error occurred: {e}")
