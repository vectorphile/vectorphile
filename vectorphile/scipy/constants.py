"""scipy.constants: physical constants (CODATA 2022, with the names of older sets), units in SI and conversions."""
import math as _math
import os as _os
import warnings as _warnings

from vectorphile.scipy._base import _in, public as _public


class ConstantWarning(DeprecationWarning):
    """A constant that the current CODATA set no longer lists was asked for"""


physical_constants, _current, _obsolete = {}, set(), set()
with open(_os.path.join(_os.path.dirname(__file__), '_codata.txt'), encoding='utf8') as _f:      # name | value | unit | uncertainty | 1 current, 2 another name of a current one, 0 obsolete
    for _line in _f:
        _name, _v, _u, _p, _now = _line.rstrip('\n').split('|'); physical_constants[_name] = (float(_v), _u, float(_p))
        if _now == '1': _current.add(_name)
        if _now == '0': _obsolete.add(_name)


def _look(key):
    if key in _obsolete:
        _warnings.warn(f"Constant '{key}' is not in current CODATA 2022 data set", ConstantWarning, stacklevel=3)
    return physical_constants[key]


def value(key):
    """The value of a constant"""
    return _look(key)[0]


def unit(key):
    """The unit of a constant"""
    return _look(key)[1]


def precision(key):
    """The relative uncertainty of a constant"""
    v = _look(key); return v[2] / v[0]


def find(sub=None, disp=False):
    """The names of the constants that contain sub"""
    r = sorted(k for k in _current if sub is None or sub.lower() in k.lower())
    if not disp: return r
    for k in r: print(k)


_cd = value
pi = _math.pi
golden = golden_ratio = (1 + _math.sqrt(5)) / 2
quetta, ronna, yotta, zetta, exa, peta, tera, giga, mega, kilo, hecto, deka = 1e30, 1e27, 1e24, 1e21, 1e18, 1e15, 1e12, 1e9, 1e6, 1e3, 1e2, 1e1
deci, centi, milli, micro, nano, pico, femto, atto, zepto, yocto, ronto, quecto = 1e-1, 1e-2, 1e-3, 1e-6, 1e-9, 1e-12, 1e-15, 1e-18, 1e-21, 1e-24, 1e-27, 1e-30
kibi, mebi, gibi, tebi, pebi, exbi, zebi, yobi = (2 ** (10 * _i) for _i in range(1, 9))

c = speed_of_light = _cd('speed of light in vacuum')
mu_0, epsilon_0 = _cd('vacuum mag. permeability'), _cd('vacuum electric permittivity')
h = Planck = _cd('Planck constant')
hbar = _cd('reduced Planck constant')
G = gravitational_constant = _cd('Newtonian constant of gravitation')
g = _cd('standard acceleration of gravity')
e = elementary_charge = _cd('elementary charge')
R = gas_constant = _cd('molar gas constant')
alpha = fine_structure = _cd('fine-structure constant')
N_A = Avogadro = _cd('Avogadro constant')
k = Boltzmann = _cd('Boltzmann constant')
sigma = Stefan_Boltzmann = _cd('Stefan-Boltzmann constant')
Wien, Rydberg = _cd('Wien wavelength displacement law constant'), _cd('Rydberg constant')

# mass, kg
gram, metric_ton, grain = 1e-3, 1e3, 64.79891e-6
lb = pound = 7000 * grain
blob = slinch = pound * g / 0.0254
slug = blob / 12
oz = ounce = pound / 16
stone, long_ton, short_ton = 14 * pound, 2240 * pound, 2000 * pound
troy_ounce = 480 * grain
troy_pound, carat = 12 * troy_ounce, 200e-6
m_e = electron_mass = _cd('electron mass')
m_p = proton_mass = _cd('proton mass')
m_n = neutron_mass = _cd('neutron mass')
m_u = u = atomic_mass = _cd('atomic mass constant')

# angle, radians
degree = pi / 180
arcmin = arcminute = degree / 60
arcsec = arcsecond = arcmin / 60

# time, seconds
minute = 60.0
hour = 60 * minute
day = 24 * hour
week, year, Julian_year = 7 * day, 365 * day, 365.25 * day

# length, metres
inch = 0.0254
foot = 12 * inch
yard = 3 * foot
mile, mil = 1760 * yard, inch / 1000
pt = point = inch / 72
survey_foot = 1200.0 / 3937
survey_mile, nautical_mile, fermi, angstrom, micron = 5280 * survey_foot, 1852.0, 1e-15, 1e-10, 1e-6
au = astronomical_unit = 149597870700.0
light_year, parsec = Julian_year * c, au / arcsec

# pressure, pascals
atm = atmosphere = _cd('standard atmosphere')
bar = 1e5
torr = mmHg = atm / 760
psi = pound * g / (inch * inch)

# area, square metres; volume, cubic metres
hectare, acre = 1e4, 43560 * foot ** 2
litre = liter = 1e-3
gallon = gallon_US = 231 * inch ** 3
fluid_ounce = fluid_ounce_US = gallon_US / 128
bbl = barrel = 42 * gallon_US
gallon_imp = 4.54609e-3
fluid_ounce_imp = gallon_imp / 160

# speed, metres per second
kmh, mph = 1e3 / hour, mile / hour
mach = speed_of_sound = 340.5
knot = nautical_mile / hour

# temperature, kelvins
zero_Celsius, degree_Fahrenheit = 273.15, 1 / 1.8

# energy, joules; power, watts; force, newtons
eV = electron_volt = elementary_charge
calorie = calorie_th = 4.184
calorie_IT, erg = 4.1868, 1e-7
Btu_th = pound * degree_Fahrenheit * calorie_th / gram
Btu = Btu_IT = pound * degree_Fahrenheit * calorie_IT / gram
ton_TNT = 1e9 * calorie_th
hp = horsepower = 550 * foot * pound * g
dyn = dyne = 1e-5
lbf = pound_force = pound * g
kgf = kilogram_force = g


def _numbers(v):
    import vectorphile.numpy as np
    v = _in(v)
    return v if isinstance(v, (int, float, complex)) else np.asarray(v)


def convert_temperature(val, old_scale, new_scale):
    """Celsius, Kelvin, Fahrenheit and Rankine, one into another"""
    v, a, b = _numbers(val), old_scale.lower(), new_scale.lower(); known = 'supported scales are Celsius, Kelvin, Fahrenheit, and Rankine'
    if a in ('celsius', 'c'): t = v + zero_Celsius
    elif a in ('kelvin', 'k'): t = v
    elif a in ('fahrenheit', 'f'): t = (v - 32) * 5 / 9 + zero_Celsius
    elif a in ('rankine', 'r'): t = v * 5 / 9
    else: raise NotImplementedError(f'{old_scale=} is unsupported: {known}')
    if b in ('celsius', 'c'): return t - zero_Celsius
    if b in ('kelvin', 'k'): return t
    if b in ('fahrenheit', 'f'): return (t - zero_Celsius) * 9 / 5 + 32
    if b in ('rankine', 'r'): return t * 9 / 5
    raise NotImplementedError(f'{new_scale=} is unsupported: {known}')


def lambda2nu(lambda_):
    """The frequency of light of this wavelength"""
    return c / _numbers(lambda_)


def nu2lambda(nu):
    """The wavelength of light of this frequency"""
    return c / _numbers(nu)


_public(globals(), 'ConstantWarning')
__all__ = [_n for _n in dir() if not _n.startswith('_')]
