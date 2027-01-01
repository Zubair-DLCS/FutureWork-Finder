from benchmarks.implicit import sample, category, encode
from benchmarks.source_data import canonical


def test_split():
    rows = [(i,y,dict(text=t,section='Discussion')) for i,(t,y) in enumerate([
        ('We should replicate this.',1), ('Future demand may rise.',0),
        ('Reserved.',1), ('We should replicate this.',1)])]
    data = {'nlp_train':{'a':rows}, 'bio_train':{}, 'cord_train':{},
            'nlp_dev':{'b':[(0,1,dict(text='Do not use.',section='Discussion'))]}}
    got = sample(data,'control',{canonical('Reserved.')})
    assert len(got)==2
    assert {category(t,y) for (t,_),y in got} == {'implicit','future_negative'}


def test_target_bounds():
    class Tokens:
        def __call__(self, texts, **kwargs):
            return {'input_ids':[list(range(n)) for n in texts]}
        def build_inputs_with_special_tokens(self, x, y):
            return x
        def create_token_type_ids_from_sequences(self, x, y):
            return [0]*len(x)
    a,b = encode(Tokens(), [(125,0),(350,0)])
    assert a['input_ids']==list(range(125))
    assert b['input_ids']==list(range(96))+list(range(254,350))
