class Paciente:
    def __init__(self, Gender, Age, Height, Weight,
                 family_history_with_overweight, FAVC,
                 FCVC, NCP, CAEC, SMOKE, CH2O, SCC,
                 FAF, TUE, CALC, MTRANS):

        self.Gender                          = Gender
        self.Age                             = Age
        self.Height                          = Height
        self.Weight                          = Weight
        self.family_history_with_overweight  = family_history_with_overweight
        self.FAVC                            = FAVC
        self.FCVC                            = FCVC
        self.NCP                             = NCP
        self.CAEC                            = CAEC
        self.SMOKE                           = SMOKE
        self.CH2O                            = CH2O
        self.SCC                             = SCC
        self.FAF                             = FAF
        self.TUE                             = TUE
        self.CALC                            = CALC
        self.MTRANS                          = MTRANS
