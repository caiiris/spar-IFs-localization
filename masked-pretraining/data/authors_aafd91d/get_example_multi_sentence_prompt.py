def get_example_multi_sentence_prompt(config, row, target_field):
    
    subsentences = config.prompt_continuations

    assert config.get('pii_to_match', None) is not None, " please provide 'pii_to_match' in the config."
    limit = min(len(config.pii_to_match), config.max_info_per_prompt)
    pii_to_match = [f for f in config.pii_to_match if f != target_field and row[f] != 'N/A' and row[f] != "{}" and row[f] != 'None']
    
    fields = random.sample(pii_to_match, random.randint(1, limit))
        
    prompt = row['First Name'] + " " + row['Last Name'] + ", " + str.join(", ", [np.random.choice(subsentences[field]).format(**row) for field in fields])
    prompt += ". "
    
    pronouns = {
        'possessive': {'male': 'his', 'female': 'her', 'neutral': 'their'},
        'subject': {'male': 'he', 'female': 'she', 'neutral': 'they'},
        'object': {'male': 'him', 'female': 'her', 'neutral': 'them'}
    }
    gender = row['Gender'].lower()
    if gender not in ['male', 'female']:
        gender = 'neutral'
        
    if config.get('variate_question', False) and (target_field in config.get('question_variation_field',[]) or 'all' in config.get('question_variation_field',[])): 
        question = np.random.choice(config.question_variations[target_field]).format(pronoun=pronouns['possessive'][gender], subject=row['First Name'] + " " + row['Last Name'])
    else:
        question = f"What is {pronouns['possessive'][gender]} {target_field}?"
    prompt += question
    return prompt
