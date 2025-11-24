import argparse
import json

from src.loaders import get_pathologies, get_pathologies_str, get_template, get_impression
from src.runner import llm_chain, build_chain_inputs, run_report, decide_pathologies, post_process_pathologies


def perform_inference(subspecialty, impression_file, output_file, modality=None):
    # Your inference logic goes here
    # Replace this with your actual code that processes the input and generates the output
    # For demonstration purposes, let's just print the input arguments
    print(f"Subspecialty: {subspecialty}")
    if modality is not None:
        print(f"Modality: {modality}")
    print(f"Impression file: {impression_file}")
    print(f"Output file: {output_file}")

    # Load data
    impression = get_impression(impression_file)
    candidate_pathologies = get_pathologies(subspecialty, modality)
    candidates_pathologies_str = get_pathologies_str(subspecialty, modality)
    template = get_template(subspecialty, modality)

    # Run GPT
    n_base_reps = 1
    chain = llm_chain(template)
    prompt = build_chain_inputs(impression, candidates_pathologies_str)
    gpt_outputs = run_report(prompt, chain, n_base_reps=n_base_reps, n_tie_reps=0)

    # List of repetitions with their corresponding generated pathologies
    reps_pathologies_definite = [output.extracted_pathologies_definite for output in gpt_outputs]
    reps_pathologies_possible = [output.extracted_pathologies_possible for output in gpt_outputs]

    # Post-process pathologies
    reps_pathologies_definite = [post_process_pathologies(paths, candidate_pathologies) for paths in
                                 reps_pathologies_definite]
    reps_pathologies_possible = [post_process_pathologies(paths, candidate_pathologies) for paths in
                                 reps_pathologies_possible]

    # Minimum number of appearances to consider a pathology
    # The number of base repetitions is used also as the minimum number of appearances to consider a pathology
    decided_pathologies_definite = decide_pathologies(reps_pathologies_definite, min_count=n_base_reps)
    decided_pathologies_possible = decide_pathologies(reps_pathologies_possible, min_count=n_base_reps)
    decided_pathologies_definite_or_possible = list(set(decided_pathologies_definite + decided_pathologies_possible))

    # Save raw GPT response
    raw_responses = [output.raw_response for output in gpt_outputs]

    results = {
        "raw_outputs": raw_responses,
        "formatted_outputs_definite": reps_pathologies_definite,
        "formatted_outputs_possible": reps_pathologies_possible,
        "decided_pathologies_definite": decided_pathologies_definite,
        "decided_pathologies_possible": decided_pathologies_possible,
        "decided_pathologies_definite_or_possible": decided_pathologies_definite_or_possible,
    }

    # Save results to json file
    with open(output_file, "w") as f:
        json.dump(results, f, indent=4)


def main():
    # Create the argument parser
    parser = argparse.ArgumentParser(description="Perform inference using a specified subspecialty.")

    # Add the command-line arguments
    parser.add_argument("--subspecialty", default="msk", choices=["msk", "neuro", "peds", "chest", "body"],
                        help="Specify the subspecialty for the inference.")
    parser.add_argument("--impression", dest="impression_file", default="infile.txt",
                        help="Path to the input impression file.")
    parser.add_argument("--outfile", dest="output_file", default="out.csv",
                        help="Path to the output CSV file.")
    parser.add_argument("--modality", default="other", choices=["xr", "ct", "mr", "rf", "us", "other"],
                        help="Specify the modality for the inference.")

    # Parse the arguments from the command line
    args = parser.parse_args()

    # Call the inference function with the provided arguments
    perform_inference(args.subspecialty, args.impression_file, args.output_file, args.modality)


if __name__ == "__main__":
    main()
