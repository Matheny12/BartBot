import random

def blend_datasets(input_files, output_file):
    print("Loading datasets...")
    combined_data = []

    # Loop through every file in our input list
    for file_name in input_files:
        try:
            with open(file_name, 'r', encoding='utf-8') as f:
                # Read the file and split it into chunks
                chunks = f.read().split('\n\n')
                
                # Clean up empty lines
                chunks = [chunk.strip() for chunk in chunks if chunk.strip()]
                print(f"Found {len(chunks)} chunks in {file_name}.")
                
                # Add these chunks to our master list
                combined_data.extend(chunks)
                
        except FileNotFoundError:
            print(f"Warning: Could not find '{file_name}'. Skipping...")

    print(f"\nTotal chunks combined: {len(combined_data)}")

    # SHUFFLE the data so the model learns them interchangeably
    print("Blending the ultimate persona...")
    random.shuffle(combined_data)

    # Write the new personality to a master file
    with open(output_file, 'w', encoding='utf-8') as f:
        for chunk in combined_data:
            f.write(chunk + '\n\n')

    print(f"Success! Your custom dataset is saved as '{output_file}'.")

# Run the blender with as many files as you want in a list!
files_to_blend = ['smart.txt', 'jokes.txt', 'clean_dictionary.txt']
blend_datasets(files_to_blend, 'ultimate_brain.txt')