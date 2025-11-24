import re
from langchain.chains import LLMChain
from langchain_openai import ChatOpenAI
from langchain.prompts import HumanMessagePromptTemplate, ChatPromptTemplate
from tqdm import tqdm
import time

import settings as s
from src.format_utils import remove_duplicates, find_elements_in_n_sublists


def llm_chain(template: str) -> LLMChain:
    """Builds a langchain LLM Chain object."""
    llm = ChatOpenAI(
        base_url="https://kong-api.prod1.nyumc.org/gpt-4o/v1.0.0/",
        default_headers={"api-key": s.AZURE_API_KEY},
        openai_api_key=s.AZURE_API_KEY,
        request_timeout=120,
        max_retries=5,
        temperature=0,
        top_p=0.95,
        frequency_penalty=0,
        presence_penalty=0,
    )

    human_message_prompt = HumanMessagePromptTemplate.from_template(template)
    prompt = ChatPromptTemplate.from_messages([human_message_prompt])

    return LLMChain(llm=llm, prompt=prompt)


def build_chain_inputs(impression:str, pathologies_str: str) -> dict[str, str]:
    return {"impression": impression, "pathologies": pathologies_str}


class PathologyExtractor:
    """Class that runs GPT on a single report and extracts the pathologies from the raw response of GPT.

    It currently extracts pathologies generated as DEFINITE or POSSIBLE by GPT.

    """
    def __init__(self, prompt, chain):
        self.prompt = prompt
        self.chain = chain

        # These variables will be assigned later
        self.raw_response = None
        self.extracted_pathologies_definite = None
        self.extracted_pathologies_possible = None
        self.extracted_pathologies_definite_plus_possible = None

    def get_definite_plus_possible_pathologies(self):
        self.extracted_pathologies_definite_plus_possible = remove_duplicates(
            self.extracted_pathologies_definite + self.extracted_pathologies_possible)

    def run(self):
        self.raw_response = generate_gpt_response(self.prompt, self.chain)
        self.extracted_pathologies_definite = extract_pathologies_from_gpt_response(self.raw_response, "DEFINITE")
        self.extracted_pathologies_possible = extract_pathologies_from_gpt_response(self.raw_response, "POSSIBLE")
        self.get_definite_plus_possible_pathologies()


def generate_gpt_response(prompt: dict[str, str], chain: LLMChain) -> str:
    """Calls the GPT API and returns the raw response."""
    response = ""
    try:
        response = chain.run(prompt)
    except Exception as e:
        print(f"Error: {e}")

    return response


def extract_pathologies_from_gpt_response(output: str, pattern: str) -> list[str]:
    """Extracts the pathologies from the raw response of GPT."""
    pattern = fr"\d+,\s*(.*),\s*[{pattern}]"
    matches = re.findall(pattern, output)

    # Lower for consistency
    matches = [match.lower() for match in matches]

    return remove_duplicates(matches)


def run_single_report(prompt: dict[str, str], chain: LLMChain) -> PathologyExtractor:
    """Wrapper function that runs GPT on a single report and formats the raw response by extracting the pathologies."""
    pathology_extractor = PathologyExtractor(prompt, chain)
    try:
        pathology_extractor.run()
        time.sleep(1)
    except Exception as e:
        print(f"Error: {e}")

    return pathology_extractor


def run_report_multiple_times(prompt: dict[str, str], chain: LLMChain, n_reps: int) -> list[PathologyExtractor]:
    """Calls the functions `run_single_report` `n_rep` times."""
    pathology_extractor_reps = []
    for _ in tqdm(range(n_reps), colour="blue", ncols=80):
        pathology_extractor = run_single_report(prompt, chain)
        if pathology_extractor.raw_response is not None:
            pathology_extractor_reps.append(pathology_extractor)

    return pathology_extractor_reps


def run_report(prompt: dict[str, str], chain: LLMChain, n_base_reps: int, n_tie_reps: int) -> list[PathologyExtractor]:
    """Runs GPT on a single prompt and extracts the pathologies from the raw response of GPT.

    The report will be run `n_base_reps` times. If the formatted responses are different, then GPT will be run again
    `n_tie_reps` times.

    """
    pathology_extractor_reps = run_report_multiple_times(prompt, chain, n_base_reps)

    # If n_tie_reps == 0, then we only run the report n_base_reps times
    if n_tie_reps > 0 and not are_formatted_reponses_equal(pathology_extractor_reps):
        tie_breaker_pathology_extractor = run_report_multiple_times(prompt, chain, n_tie_reps)
        pathology_extractor_reps.extend(tie_breaker_pathology_extractor)

    return pathology_extractor_reps


def are_formatted_reponses_equal(responses: list[PathologyExtractor]) -> bool:
    """Check if the formatted responses of GPT are equal."""
    formatted_responses = [output.extracted_pathologies_definite_plus_possible for output in responses]

    # Convert the first sublist to a set for comparison
    first_sublist_set = set(formatted_responses[0])

    return all(set(sublist) == first_sublist_set for sublist in formatted_responses[1:])


def decide_pathologies(generated_pathologies: list[list[str]], min_count: int) -> list[str]:
    """Decides the final extracted pathologies given a list of repetitions with a list of pathologies each.

    It takes the multiple lists generated by GPT and returns a single list with all pathologies that appear in at least
    `min_count` of those lists.

    Those lists are saved in the attribute `pathology_attribute` of the PathologyExtractor class.

    """
    return sorted(find_elements_in_n_sublists(generated_pathologies, min_count))


def remove_labels_not_in_candidate_pathologies(generated_pathologies: list[str],
                                               candidate_pathologies: set[str]) -> list[str]:
    return [pathology for pathology in generated_pathologies if pathology in candidate_pathologies]


def remove_apostrophes(pathologies: list[str]) -> list[str]:
    return [pathology.replace("'", "") for pathology in pathologies]


def post_process_pathologies(pathologies: list[str], candidate_pathologies: list[str]) -> list[str]:
    """Post-process the pathologies extracted by GPT.

    Currently, there are two post-processing steps. Importantly, they must follow this order:
    1. Remove pathologies not in the list of candidate pathologies
    2. Remove apostrophes to conform to Visage style
    """
    # Use set for faster lookup
    pathologies = remove_labels_not_in_candidate_pathologies(pathologies, set(candidate_pathologies))
    pathologies = remove_apostrophes(pathologies)

    return pathologies
